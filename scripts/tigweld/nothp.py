# nothp.py <program> <arguments>...: starts a program without transparent huge pages
import ctypes
import os
import sys

PR_SET_THP_DISABLE = 41
if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
    print("nothp: prctl failed, the program runs with huge pages", file=sys.stderr)
os.execvp(sys.argv[1], sys.argv[1:])
