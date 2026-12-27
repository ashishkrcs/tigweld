#include "server-slot-sched.h"

#include "common.h"
#include "file-lock.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>
#include <unordered_map>
#include <unordered_set>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

server_prompt::checkpoint_list::const_iterator server_prompt::get_spare_checkpoint(bool share_start) const {
    // the first one is at the end of the system prompt, a chat that the client shortened needs it
    auto res = checkpoints.size() > 1 ? std::next(checkpoints.begin()) : checkpoints.begin();
    if (!share_start) {
        return res;
    }

    // other prompts often leave this one at the end of the system prompt or at the last user message
    auto it_system = checkpoints.end();
    auto it_user   = checkpoints.end();
    for (auto it = checkpoints.begin(); it != checkpoints.end(); ++it) {
        if ((*it)->n_tokens <= n_system) {
            it_system = it;
        }
        if ((*it)->n_tokens <= last_user_pos) {
            it_user = it;
        }
    }

    // the one that leaves the smallest gap, but not the newest one
    int64_t gap_best = INT64_MAX;
    int64_t n_prev   = 0;
    for (auto it = checkpoints.begin(); std::next(it) != checkpoints.end(); ++it) {
        const int64_t gap = (*std::next(it))->n_tokens - n_prev;
        if (it != it_system && it != it_user && gap < gap_best) {
            gap_best = gap;
            res      = it;
        }
        n_prev = (*it)->n_tokens;
    }

    return res;
}

// a client that shortens a chat keeps its start and its last messages: the end of the old prompt stands again behind the common prefix
// n_prefix: size of the common prefix
static bool is_compacted(const server_tokens & tokens_old, const server_tokens & tokens_new, size_t n_prefix) {
    const size_t n_run  = 16;
    const size_t n_runs = 6;

    if (tokens_old.size() < n_run*n_runs) {
        return false;
    }

    // the last runs of the old prompt, in order, one of them can be missing: the same text can have other tokens
    size_t n_found = 0;
    size_t pos = n_prefix;
    for (size_t i = tokens_old.size() - n_run*n_runs; i < tokens_old.size(); i += n_run) {
        for (size_t j = pos; j + n_run <= tokens_new.size(); j++) {
            size_t n = 0;
            while (n < n_run && tokens_old[i + n] != LLAMA_TOKEN_NULL && tokens_old[i + n] == tokens_new[j + n]) {
                n++;
            }
            if (n == n_run) {
                n_found++;
                pos = j + n_run;
                break;
            }
        }
    }

    return n_found + 1 >= n_runs;
}

// a new prompt takes the place of the old one: the old chat may go on later, and then it needs a long part that would be lost
static bool drops_end(const server_tokens & tokens_old, const server_tokens & tokens_new, size_t n_prefix) {
    const size_t n_lost_min = 1024;

    return n_prefix + n_lost_min <= tokens_old.size() && !is_compacted(tokens_old, tokens_new, n_prefix);
}

//
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (in.bad() || !in.is_open()) {
        throw std::ios_base::failure("cannot read cache file");
    }
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void consume_bytes(uint64_t & remaining, uint64_t size) {
    if (size > remaining) {
        throw std::runtime_error("invalid cache file size");
    }
    remaining -= size;
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

// reads the header and the tokens, the stream is left at the start of the state
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    uint64_t remaining = entry.size;
    consume_bytes(remaining, sizeof(header));
    consume_bytes(remaining, header.size_tokens);
    consume_bytes(remaining, header.size_main);
    consume_bytes(remaining, header.size_drft);
    if (header.size_tokens % sizeof(llama_token) != 0 || header.size_checkpoints != remaining ||
            header.n_checkpoints > remaining / sizeof(server_cache_disk_checkpoint)) {
        throw std::runtime_error("invalid header");
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    auto & tokens = entry.prompt.tokens;
    tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (tokens.size() != header.n_tokens || make_name(compat, tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

// the stream is left at the start of the data
static server_cache_disk_checkpoint read_checkpoint_header(std::ifstream & in, uint64_t & remaining, common_prompt_checkpoint & ckpt) {
    server_cache_disk_checkpoint header;
    consume_bytes(remaining, sizeof(header));
    read_bytes(in, &header, sizeof(header));
    consume_bytes(remaining, header.size_tgt);
    consume_bytes(remaining, header.size_dft);
    consume_bytes(remaining, header.size_spec);

    ckpt.n_tokens = header.n_tokens;
    ckpt.pos_min  = header.pos_min;
    ckpt.pos_max  = header.pos_max;

    return header;
}

// reads what the index needs: the tokens and the positions of the checkpoints
static void read_index(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry) {
    const auto header = read_header(in, compat, has_mtmd, entry);
    in.seekg(header.size_main + header.size_drft, std::ios::cur);

    uint64_t remaining = header.size_checkpoints;
    for (uint64_t i = 0; i < header.n_checkpoints; i++) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        const auto ckpt_header = read_checkpoint_header(in, remaining, *ckpt);
        in.seekg(ckpt_header.size_tgt + ckpt_header.size_dft + ckpt_header.size_spec, std::ios::cur);

        entry.prompt.checkpoints.push_back(std::move(ckpt));
    }
    if (remaining != 0) {
        throw std::runtime_error("invalid checkpoint size");
    }
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock_path((this->dir / ".lock").string()) {
    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return;
    }
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.prompt.tokens.empty();
    });

    SRV_INF("disk prompt cache '%s', id %s: %zu prompts, %zu other files, %.3f MiB (limit: %.3f MiB)\n",
            this->dir.string().c_str(), this->compat.c_str(), n_usable, entries.size() - n_usable, size_entries() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        const auto size_file = file.file_size(ec);
        if (ec || size_file > SIZE_MAX) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = size_file;
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end() && !it->prompt.tokens.empty()) {
                // the header of a known file is not read again
                entry.prompt = std::move(it->prompt);
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    read_index(in, compat, has_mtmd, entry);
                } catch (const std::ios_base::failure & e) {
                    SRV_WRN("skipping '%s': %s\n", name.c_str(), e.what());
                    entry.prompt.clear();
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    entry.prompt.clear();
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    dir_mtime = fs::last_write_time(dir, ec);
}

size_t server_prompt_cache_disk::size_entries() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    if (is_writing) {
        return stats_before;
    }

    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size_entries();
    return res;
}

void server_prompt_cache_disk::wait() const {
    if (!writer.joinable()) {
        return;
    }

    const int64_t t_start = ggml_time_us();
    writer.join();

    const double t_ms = (ggml_time_us() - t_start) / 1000.0;
    if (t_ms > 100.0) {
        SRV_INF("waited %.0f ms for the prompts that are saved to the disk\n", t_ms);
    }
}

void server_prompt_cache_disk::save_later(std::list<server_prompt_cache_state> && states) {
    wait();

    stats_before = get_stats();
    is_writing   = true;

    writer = std::thread([this, states = std::move(states)]() mutable {
        for (; !states.empty(); states.pop_front()) {
            try {
                write(states.front(), fs::file_time_type::clock::now());
            } catch (const std::exception & e) {
                SRV_ERR("failed to save a prompt to the disk: %s\n", e.what());
            }
        }
        is_writing = false;
    });
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    fs::remove(dir / it->name, ec);

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it, fs::file_time_type t_used) {
    std::error_code ec;
    it->t_used = t_used;
    fs::last_write_time(dir / it->name, t_used, ec);

    const auto it_newer = std::find_if(entries.begin(), entries.end(), [&](const auto & cur) {
        return cur.t_used > t_used;
    });
    entries.splice(it_newer, entries, it);
}

// tool calls can put the last user message several tasks back
// share_start: other chats can share a part of the system prompt, so some checkpoints inside it stay too
static std::vector<std::shared_ptr<const common_prompt_checkpoint>> select_checkpoints(const server_prompt & prompt, bool share_start) {
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> res;
    if (prompt.checkpoints.empty()) {
        return res;
    }

    // not created by a task, e.g. loaded from a file: nothing is known about them
    const int id_task = prompt.checkpoints.back()->id_task;
    if (id_task == -1) {
        return { prompt.checkpoints.begin(), prompt.checkpoints.end() };
    }

    const common_prompt_checkpoint * ckpt_system = nullptr;
    const common_prompt_checkpoint * ckpt_user   = nullptr;
    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->n_tokens <= prompt.n_system) {
            ckpt_system = ckpt.get();
        }
        if (ckpt->n_tokens <= prompt.last_user_pos) {
            ckpt_user = ckpt.get();
        }
    }

    // each one makes the file larger
    const int64_t n_system_step = std::clamp(prompt.n_system/3, 1, 8192);

    int64_t n_last = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        const bool is_system_step = share_start && ckpt->n_tokens <= prompt.n_system && ckpt->n_tokens >= n_last + n_system_step;
        if (ckpt->id_task == id_task || is_system_step || ckpt.get() == ckpt_system || ckpt.get() == ckpt_user) {
            res.push_back(ckpt);
            n_last = ckpt->n_tokens;
        }
    }

    return res;
}

bool server_prompt_cache_disk::save(const server_prompt & prompt, const server_state_slot & slot) {
    wait();

    const size_t size_main =                llama_state_seq_get_size_ext(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
    const size_t size_drft = slot.ctx_dft ? llama_state_seq_get_size_ext(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

    const auto write_piece = [](const void * data, size_t size, void * user_data) {
        auto & out = *(std::ofstream *) user_data;
        write_bytes(out, data, size);
        return out.good();
    };

    return write(prompt, size_main, size_drft, [&](std::ofstream & out) {
        return llama_state_seq_write(slot.ctx_tgt, slot.id, write_piece, &out) == size_main &&
            (!slot.ctx_dft || llama_state_seq_write(slot.ctx_dft, slot.id, write_piece, &out) == size_drft);
    }, fs::file_time_type::clock::now());
}

bool server_prompt_cache_disk::write(const server_prompt_cache_state & state, fs::file_time_type t_used) {
    const auto & data = state.data;

    return write(state.prompt, data.main.size(), data.drft.size(), [&data](std::ofstream & out) {
        write_bytes(out, data.main.data(), data.main.size());
        write_bytes(out, data.drft.data(), data.drft.size());
        return true;
    }, t_used);
}

bool server_prompt_cache_disk::write(const server_prompt & prompt, size_t size_main, size_t size_drft, const std::function<bool(std::ofstream &)> & write_state, fs::file_time_type t_used) {
    const auto & tokens = prompt.tokens;

    if (tokens.empty() || size_main == 0) {
        return false;
    }
    if (!are_lora_equal(prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const auto checkpoints = select_checkpoints(prompt, share_start);
    const std::string name = make_name(compat, tokens.get_hash());

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = size_main;
    header.size_drft     = size_drft;

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it, t_used);
            return true;
        }
    }

    // files that were used after this prompt make no room for it, a time in the future does not count
    size_t size_newer = 0;
    const auto t_now  = fs::file_time_type::clock::now();
    for (const auto & entry : entries) {
        size_newer += entry.t_used > t_used && entry.t_used <= t_now ? entry.size : 0;
    }
    if (limit_size > 0 && size_newer + size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - no room on disk for an old prompt with %zu tokens, skipping\n", tokens.size());
        return false;
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);

    std::error_code ec;

    const auto remove_oldest = [&] {
        SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
        remove(entries.begin());
        stats.n_evictions++;
    };

    // the drive can be full before the limit is reached
    if (const auto space = fs::space(dir, ec).available; space < size_file && space + size_entries() - size_newer >= size_file) {
        while (!entries.empty() && fs::space(dir, ec).available < size_file) {
            remove_oldest();
        }
    }

    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        const bool ok = write_state(out);

        for (const auto & ckpt : checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        out.close();
        if (!ok || !out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name = name;
    entry.size = size_file;

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.prompt.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (const auto & ckpt : checkpoints) {
        auto cur = std::make_shared<common_prompt_checkpoint>();
        cur->update_pos(ckpt->n_tokens, ckpt->pos_min, ckpt->pos_max);
        entry.prompt.checkpoints.push_back(std::move(cur));
    }

    for (auto it = entries.begin(); it != entries.end();) {
        const size_t n_cur = it->prompt.tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->prompt.tokens) == n_cur) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", n_cur, it->name.c_str());
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size_entries() > limit_size - size_file) {
            remove_oldest();
        }
    }

    entries.push_back(std::move(entry));
    touch(std::prev(entries.end()), t_used);
    dir_mtime = fs::last_write_time(dir, ec);

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, %.0f ms, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0, name.c_str());

    return true;
}

static bool is_better_match(size_t lcp, float f_keep, size_t lcp_best, float f_keep_best) {
    return f_keep >= 0.25f && f_keep > f_keep_best && lcp > lcp_best;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min + min_tokens;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->prompt.tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = it->prompt.get_shareable_prefix(tokens, exact);

        // with share_start the start of a long chat is enough, and the smaller file is faster
        const bool is_better = share_start ?
            n_prefix_cur > n_prefix_best || (it_best != entries.end() && n_prefix_cur == n_prefix_best && it->size < it_best->size) :
            is_better_match(n_prefix_cur, float(n_prefix_cur) / n_cur, n_prefix_best, f_keep_min);

        if (is_better) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    wait();
    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }
    touch(it, fs::file_time_type::clock::now()); // the save of the current prompt must not remove this file to make room
    return true;
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min,
        const server_state_slot * slot, bool * lost) {
    wait();
    if (find(tokens, n_prefix_min, n_tokens_max, f_keep_min) == entries.end()) {
        std::error_code ec;
        if (fs::last_write_time(dir, ec) == dir_mtime && !ec) {
            return false;
        }
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->prompt.tokens.size());

    return read(it, state, slot, lost);
}

// not a problem of the file, it can work later
struct server_state_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

static void read_state(std::ifstream & in, llama_context * ctx, int32_t id, size_t size) {
    struct source {
        std::ifstream & in;
        size_t          remaining;
    } src = { in, size };

    const size_t n = llama_state_seq_read(ctx, id, [](void * data, size_t size, void * user_data) {
        auto & src = *(source *) user_data;
        if (size > src.remaining) {
            return false;
        }
        src.remaining -= size;
        src.in.read((char *) data, size);
        return src.in.good();
    }, &src);

    if (n != size) {
        throw server_state_error("the state cannot be restored");
    }
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state, const server_state_slot * slot, bool * lost) {
    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->name, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header = read_header(in, compat, has_mtmd, cur);

        res.prompt.tokens = std::move(cur.prompt.tokens);

        const auto pos_state = in.tellg();
        if (slot) {
            if ((header.size_drft > 0) != (slot->ctx_dft != nullptr)) {
                throw server_state_error("the draft context is not the same");
            }
            in.seekg(header.size_main + header.size_drft, std::ios::cur);
        } else {
            res.data.main.resize(header.size_main);
            res.data.drft.resize(header.size_drft);
            read_bytes(in, res.data.main.data(), header.size_main);
            read_bytes(in, res.data.drft.data(), header.size_drft);
        }

        uint64_t remaining = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            const auto ckpt_header = read_checkpoint_header(in, remaining, *ckpt);
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }

        // at the end, because the old state of the slot is gone after it
        if (slot) {
            in.seekg(pos_state);
            *lost = true;
            read_state(in, slot->ctx_tgt, slot->id, header.size_main);
            if (slot->ctx_dft) {
                read_state(in, slot->ctx_dft, slot->id, header.size_drft);
            }
            *lost = false;
        }
    } catch (const server_state_error & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, %.0f ms, '%s'\n", it->prompt.tokens.size(), it->size / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0, it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it, fs::file_time_type::clock::now());

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft) {
    std::string buf;

    compat_add(buf, id_tgt);
    for (const auto & path : params.model.get_paths()) {
        compat_add_file(buf, path);
    }
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);
    compat_add(buf, (uint8_t) id_dft.has_value());
    if (id_dft) {
        compat_add(buf, *id_dft);
        compat_add(buf, (uint64_t) params.speculative.types.size());
        for (const auto type : params.speculative.types) {
            compat_add(buf, (int32_t) type);
        }
    }

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (uint8_t) params.swa_full);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

size_t server_ram_room() {
    static const size_t ram_keep = [] {
        const char * env = getenv("TIGWELD_RAM_KEEP_MIB");
        const size_t res = env ? (size_t) std::max(0, atoi(env)) << 20 : 0;
        if (res > 0) {
            SRV_WRN("TIGWELD_RAM_KEEP_MIB = %s\n", env);
        }
        return res;
    }();
    const size_t room  = llama_state_grow_room();
    const size_t avail = ram_keep > 0 ? llama_get_memory_available() : 0;
    return avail == 0 ? room : std::min(room, avail - std::min(avail, ram_keep));
}

size_t server_prompt_cache::size(const server_prompt * prompt_new) const {
    size_t res = 0;

    std::unordered_set<const common_prompt_checkpoint *> seen;
    const auto add_checkpoints = [&](const server_prompt & prompt) {
        for (const auto & ckpt : prompt.checkpoints) {
            if (seen.insert(ckpt.get()).second) {
                res += ckpt->size();
            }
        }
    };

    for (const auto & state : states) {
        res += state.data.size();
        add_checkpoints(state.prompt);
    }
    if (prompt_new) {
        add_checkpoints(*prompt_new);
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

bool server_prompt_cache::make_ram_room(size_t size, const server_prompt_cache_state * keep, bool all) {
    size_t room = server_ram_room();
    if (room < size && disk) {
        save_dropped();
        disk->wait();
        room = server_ram_room();
    }
    if (room >= size) {
        return true;
    }

    if (!all) {
        size_t size_drop = 0;
        // a checkpoint leaves the RAM with the last prompt that has it
        std::unordered_map<const common_prompt_checkpoint *, long> n_drop;
        for (const auto & state : states) {
            if (&state == keep) {
                continue;
            }
            size_drop += state.data.size() + state.data.size_rows;
            for (const auto & ckpt : state.prompt.checkpoints) {
                size_drop += ++n_drop[ckpt.get()] == ckpt.use_count() ? ckpt->size() : 0;
            }
        }
        if (room + size_drop < size) {
            return false;
        }
    }

    for (auto it = states.begin(); it != states.end() && room < size; room = server_ram_room()) {
        if (&*it == keep) {
            ++it;
            continue;
        }
        SRV_WRN(" - %.0f MiB of RAM needed, %.0f MiB free: removing the saved prompt with %d tokens (%.0f MiB)\n", size / (1024.0 * 1024.0), room / (1024.0 * 1024.0),
                it->prompt.n_tokens(), (it->size() + it->data.size_rows) / (1024.0 * 1024.0));

        save_to_disk(*it);
        it = states.erase(it);
    }

    return room >= size;
}

void server_prompt_cache::drop_starts(const server_prompt & prompt, const server_prompt_cache_state * keep) {
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (&*it != keep && len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft, const server_prompt_cache_state * keep, size_t size_other, bool * no_room) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache. With a disk cache they go there
    if (limit_size > 0 && state_size_new > limit_size && !disk) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    drop_starts(prompt, keep);

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size(&prompt) + state_size_tgt + state_size_dft > limit_size) {
            auto it = states.begin();
            if (&*it == keep && ++it == states.end()) {
                if (share_start && disk) {
                    // over the limit until update(), then the needed one is in its slot
                    break;
                }
                SRV_WRN(" - no room for this prompt (%d tokens) next to the one that is needed now (%d tokens), it is not saved\n",
                        prompt.n_tokens(), keep->prompt.n_tokens());
                return nullptr;
            }

            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    it->size() / (1024.0 * 1024.0));

            drop(it);
        }
    }

    // the checkpoints are in the RAM already
    if (!make_ram_room(state_size_tgt + state_size_dft + size_other, keep, false)) {
        SRV_WRN(" - not enough RAM for a prompt with %d tokens (%.0f MiB), it %s\n", prompt.n_tokens(), (state_size_tgt + state_size_dft + size_other) / (1024.0 * 1024.0),
                disk && no_room ? "goes straight to the disk" : "is not saved");
        if (no_room) {
            *no_room = true;
        }
        return nullptr;
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ prompt.clone(),
        /*.data   =*/ {
            /*.main      =*/ std::move(state_data_tgt),
            /*.drft      =*/ std::move(state_data_dft),
            /*.main_rows =*/ {},
            /*.drft_rows =*/ {},
        },
    });

    return &states.back();
}

bool server_prompt_cache::save_slot(const server_prompt & prompt, const server_state_slot & slot, const server_prompt_cache_state * keep) {
    if (!disk || !disk->save(prompt, slot)) {
        return false;
    }
    drop_starts(prompt, keep);

    return true;
}

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state, fs::file_time_type t_used) {
    if (disk && state.data.main_rows) {
        // TODO: write the rows too
        SRV_WRN(" - a prompt with %d tokens is not saved to disk, its K and V are not in the state\n", state.prompt.n_tokens());
        return;
    }
    if (disk) {
        disk->save(state, t_used);
    }
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::drop(std::list<server_prompt_cache_state>::iterator it) {
    if (share_start && disk && !it->data.main_rows) {
        const auto next = std::next(it);
        dropped.splice(dropped.end(), states, it);
        return next;
    }

    save_to_disk(*it);
    return states.erase(it);
}

void server_prompt_cache::save_dropped() {
    if (!dropped.empty()) {
        disk->save_later(std::move(dropped));
        dropped.clear();
    }
}

void server_prompt_cache::flush_to_disk(fs::file_time_type t_used) {
    states.splice(states.begin(), dropped);

    // the newest one first, the server can be killed before the end. The files keep the order of the states
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        t_used -= std::chrono::milliseconds(1);
        save_to_disk(*it, t_used);
    }
}

// a copy of a saved prompt must save the slot at least this many tokens
static constexpr int n_copy_min = 256;

// K and V of a parked prompt can only move
bool server_prompt_cache::is_copied(const server_prompt_cache_state & state, const server_tokens & tokens_new, size_t lcp) const {
    return share_start && !state.data.main_rows && drops_end(state.prompt.tokens, tokens_new, lcp);
}

server_prompt_match server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    const auto get_match = [&](const server_prompt & cur, std::list<server_prompt_cache_state>::const_iterator it) {
        server_prompt_match res;
        res.it      = it;
        res.lcp     = cur.tokens.get_common_prefix(tokens_new);
        res.n_reuse = cur.get_shareable_prefix(tokens_new, exact);
        res.f_keep  = cur.tokens.empty() ? -1.0f : float(res.lcp) / cur.tokens.size();
        return res;
    };

    server_prompt_match best;
    best.it = states.cend();

    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    if (!lora_should_clear_cache(prompt.lora, lora_new)) {
        best = get_match(prompt, states.cend());
    }

    const float f_keep_slot = best.f_keep;

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", best.f_keep, float(best.lcp) / tokens_new.size());

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const auto cur = get_match(it->prompt, it);

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, n_reuse = %7d, f_keep = %.3f, f_sim = %.3f\n",
                it->prompt.tokens.size(), cur.lcp, cur.n_reuse, cur.f_keep, float(cur.lcp) / tokens_new.size());

        bool is_better = false;
        if (share_start && !it->data.main_rows) {
            // no long end is lost, so only the gain matters
            is_better = cur.n_reuse >= best.n_reuse + n_copy_min ||
                (!is_copied(*it, tokens_new, cur.lcp) && is_better_match(cur.n_reuse, cur.f_keep, best.n_reuse, best.f_keep));
        } else {
            // the end of this state is lost
            is_better = is_better_match(cur.n_reuse, cur.f_keep, best.n_reuse, std::max(best.f_keep, f_keep_slot));
        }

        if (is_better) {
            best = cur;
        }
    }

    if (best.it != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", best.f_keep, float(best.lcp) / tokens_new.size());
    }

    return best;
}

const server_prompt_cache_state * server_prompt_cache::find_keep(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    const auto best = find_better(prompt, tokens_new, lora_new);
    if (best.it == states.cend()) {
        return nullptr;
    }

    // alloc() does not have to choose then, see there
    if (share_start && disk) {
        return &*best.it;
    }

    // the start of another chat is not worth a whole one
    return !is_copied(*best.it, tokens_new, best.lcp) && best.it->prompt.tokens.size() > prompt.tokens.size() ? &*best.it : nullptr;
}

bool server_prompt_cache::can_use_disk(const server_prompt_match & best, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    return disk && !lora_should_clear_cache(disk->lora, lora_new) && (size_t) best.n_reuse + disk->min_tokens < tokens_new.size();
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const {
    const auto best = find_better(prompt, tokens_new, lora_new);
    if (best.it != states.cend()) {
        return true;
    }

    return can_use_disk(best, tokens_new, lora_new) && disk->has_better(tokens_new, best.n_reuse, n_ctx_slot, best.f_keep);
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot, bool keep) {
    const auto best = find_better(prompt, tokens_new, lora_new);

    if (can_use_disk(best, tokens_new, lora_new)) {
        const server_state_slot slot = { ctx_tgt, ctx_dft, id_slot };

        server_prompt_cache_state state;
        bool lost = false;
        if (disk->load(tokens_new, best.n_reuse, n_ctx_slot, state, best.f_keep, &slot, &lost)) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
            if (state.prompt.tokens.get_common_prefix(tokens_new) == state.prompt.tokens.size()) {
                SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
            }

            prompt      = std::move(state.prompt);
            prompt.lora = disk->lora;
            return true;
        }
        if (lost) {
            return false;
        }
    }

    if (best.it == states.cend()) {
        // the place where a known chat has changed
        int n_same = 0;
        int n_cached = 0;
        for (const auto & state : states) {
            const int n = state.prompt.tokens.get_common_prefix(tokens_new);
            if (n > n_same) {
                n_same   = n;
                n_cached = state.prompt.n_tokens();
            }
        }
        if (n_same > 0) {
            SRV_INF("slot %d: no saved prompt is used, the closest one has %d tokens, the first %d of %zu are the same\n", id_slot, n_cached, n_same, tokens_new.size());
        }
        return true;
    }

    // K and V of a parked prompt can only move
    if (keep && best.it->data.main_rows) {
        return true;
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(best.it, best.it);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        const bool has_draft_state = !it_best->data.drft.empty();
        if (has_draft_state != (ctx_dft != nullptr)) {
            SRV_WRN("%s", "cached prompt does not match the draft context, skipping\n");
            states.erase(it_best);
            return true;
        }

        // K and V move back, so a failure after this point costs the entry
        const bool parked = it_best->data.main_rows != nullptr;
        const llama_state_seq_flags flags = parked ? LLAMA_STATE_SEQ_FLAGS_NO_ROWS : LLAMA_STATE_SEQ_FLAGS_NONE;
        if (parked && (!llama_state_seq_unpark(ctx_tgt, id_slot, it_best->data.main_rows.get()) ||
                       (ctx_dft && !llama_state_seq_unpark(ctx_dft, id_slot, it_best->data.drft_rows.get())))) {
            SRV_ERR("%s", "failed to bring back K and V of a cached prompt\n");
            states.erase(it_best);

            return false;
        }

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, flags);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);
                if (parked) {
                    states.erase(it_best);
                }

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (ctx_dft) {
                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, flags);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);
                    if (parked) {
                        states.erase(it_best);
                    }

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (best.lcp == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        if (keep || is_copied(*it_best, tokens_new, best.lcp)) {
            SRV_INF("slot %d: copied a saved prompt with %d tokens, the first %d are needed\n", id_slot, it_best->prompt.n_tokens(), best.lcp);

            prompt = it_best->prompt.clone();

            // the oldest one is dropped first
            states.splice(states.end(), states, it_best);
        } else {
            prompt = std::move(it_best->prompt);

            states.erase(it_best);
        }

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            drop(states.begin());
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            drop(states.begin());
        }
    }

    save_dropped();

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // a new request would take the cells that a paused request needs to resume, so it waits
    for (const auto & slot : slots) {
        if (slot.is_paused) {
            return {};
        }
    }

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;
        size_t lcp_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;
                lcp_best = lcp_len;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = !skip_compacted || !is_compacted(ret->prompt->tokens, task.tokens, lcp_best);

                if (!update_cache) {
                    SLT_INF(*ret, "the new prompt is a shorter form of this chat, the old state (%d tokens) is not saved\n", ret->prompt->n_tokens());
                }
            } else if (prompt_cache && prompt_cache->share_start) {
                update_cache = drops_end(ret->prompt->tokens, task.tokens, lcp_best);
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx);

    return { ret->id, update_cache };
}

int32_t server_prompt::get_shareable_prefix(const server_tokens & input, bool exact) const {
    const int32_t n = tokens.get_common_prefix(input);
    const bool has_new_tokens = n < (int32_t) input.size();
    if (!exact || n == 0 || (n == n_tokens() && has_new_tokens)) {
        return n;
    }

    // the live state is past the split, only a checkpoint can be shared
    return get_reuse(n, has_new_tokens, 0, INT32_MAX).n_past;
}

server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const {
    server_slot_donor ret;

    int32_t n_done_best = 0;

    for (const auto & slot : slots) {
        if (!slot.can_donate || !slot.is_processing || slot.task == nullptr || slot.id == id_slot) {
            continue;
        }

        // what the slot has now, and what it has once its prompt is processed
        const int32_t n_done = slot.prompt->get_shareable_prefix(task.tokens, donor_exact);
        int32_t       n_cur  = slot.task->tokens.get_common_prefix(task.tokens);

        if (donor_exact) {
            // the task needs at least 1 token of its own to evaluate [TAG_PROMPT_LOGITS]
            if (n_cur > 0 && n_cur == (int32_t) task.tokens.size()) {
                n_cur--;

                // the split would be inside a media chunk
                if (task.tokens[n_cur] == LLAMA_TOKEN_NULL) {
                    n_cur = 0;
                }
            }

            // the slot is already past the shared tokens
            if (slot.n_task_done > n_cur) {
                n_cur = 0;
            }
        }

        n_cur = std::max(n_cur, n_done);

        SLT_TRC(slot, " - checking donor, n_tokens = %d, n_done = %d, n_have = %d\n", n_cur, n_done, n_have);

        if (n_cur < n_have + n_donor_min) {
            continue;
        }

        // the longest prefix wins, then the slot that is the furthest along
        if (n_cur > ret.n_tokens || (n_cur == ret.n_tokens && n_done > n_done_best)) {
            ret         = { slot.id, n_cur };
            n_done_best = n_done;
        }
    }

    return ret;
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}
