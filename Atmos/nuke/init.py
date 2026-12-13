import nuke

nuke.addOnScriptLoad(lambda: __import__("aeatmos_nuke").repair_noise_paths())
