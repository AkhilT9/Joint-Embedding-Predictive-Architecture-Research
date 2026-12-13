"""Start (or continue) phase 2 in the background.  Log: /content/work_dir/phase2.out
Usage: colab exec -s jepa-t4 -f colab\\colab_phase2.py"""
import subprocess
out = open("/content/work_dir/phase2.out", "a")
p = subprocess.Popen(["bash", "/content/jepa/colab/run_phase2.sh"], stdout=out, stderr=subprocess.STDOUT,
                     start_new_session=True)
print("launched pid", p.pid)
