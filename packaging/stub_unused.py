# MediaPipe imports these at startup for plotting and audio input, which this app
# never touches. Empty stand-ins keep about 30 MB out of the build.
import sys
import types


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


pyplot = stub("matplotlib.pyplot")
stub("matplotlib", pyplot=pyplot, __path__=[])
stub("sounddevice")
