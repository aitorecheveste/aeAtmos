import sys

import nuke

nuke.addOnScriptLoad(lambda: __import__("aeatmos_nuke").repair_noise_paths())

if __import__("blink_node").terminal_without_gpu():
    sys.stderr.write("\n%s\nScripts that contain aeAtmos nodes will not finish loading or rendering.\n\n"
                     % __import__("blink_node").GPU_REQUIRED)
