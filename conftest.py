import sys
import types

try:
    import resource                       
except ModuleNotFoundError:              
    sys.modules["resource"] = types.SimpleNamespace(
        RLIMIT_AS=0,
        getrlimit=lambda *args: (0, 0),
        setrlimit=lambda *args: None,
    )
