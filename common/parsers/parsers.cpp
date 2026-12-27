#include "parsers.h"

#include "log.h"

#include <unordered_map>

void foreach_function(const json & tools, const std::function<void(size_t, const json &)> & fn) {
    for (size_t i = 0; i < tools.size(); i++) {
        const auto & tool = tools[i];
        if (!tool.contains("type") || tool.at("type") != "function" || !tool.contains("function")) {
            LOG_INF("Skipping tool without function: %s", tool.dump(2).c_str());
            continue;
        }
        fn(i, tool);
    }
}

void foreach_parameter(const json & function, const std::function<void(size_t, const common_chat_schema_property &, const common_chat_schema_document_ptr &)> & fn) {
    auto         params = common_chat_tool_parameters(function);
    auto         doc    = std::make_shared<const common_chat_schema_document>(common_chat_schema_from_json(params));
    const auto * object = dynamic_cast<const common_chat_schema_object *>(doc->root.get());
    if (!object) {
        return;
    }
    for (size_t i = 0; i < object->properties.size(); i++) {
        fn(i, object->properties[i], doc);
    }
}

std::optional<json> messages_with_tool_names(const json & messages) {
    const auto has_no_name = [](const json & msg) {
        return msg.value("role", "") == "tool" && msg.value("name", "").empty() && msg.contains("tool_call_id");
    };

    std::vector<size_t> results;
    std::unordered_map<std::string, std::string> names;
    for (size_t i = 0; i < messages.size(); i++) {
        const auto & msg = messages[i];
        if (has_no_name(msg)) {
            results.push_back(i);
        }
        if (msg.contains("tool_calls")) {
            for (const auto & call : msg.at("tool_calls")) {
                if (call.contains("id")) {
                    names[call.at("id").get<std::string>()] = call.at("function").at("name").get<std::string>();
                }
            }
        }
    }
    if (results.empty()) {
        return std::nullopt;
    }

    json copy = messages;
    for (const size_t i : results) {
        const auto it = names.find(copy[i].at("tool_call_id").get<std::string>());
        if (it != names.end()) {
            copy[i]["name"] = it->second;
        }
    }
    return copy;
}
