"""Portable paper commands; paths are resolved from this file, not the caller's cwd."""
import os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault('MPLCONFIGDIR','/tmp/malecns-paper-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
COMMANDS={
 'prepare-odor':'prepare_door_patterns',
 'plot-fig3':'plot_figure3','plot-fig3-anatomy':'plot_figure3_anatomy',
 'plot-fig4-function':'plot_figure4_function','plot-fig4-structure':'plot_figure4_structure',
 'analyze-fig3':'analyze_figure3','analyze-early-late':'analyze_early_late',
 'analyze-membership':'analyze_cell_membership','analyze-network':'analyze_network_metrics',
 'train':'train_baseline','dense-replay':'densify_figure3_seed5',
 'verify-network':'verify_network_panels',
 'verify':'verify_package','smoke-model':'smoke_model',
}
if len(sys.argv)<2 or sys.argv[1] not in COMMANDS:
 print('Usage: python run.py <command> [options]\nCommands:\n  '+'\n  '.join(COMMANDS));sys.exit(0 if len(sys.argv)<2 else 2)
if os.environ.get('MALECNS_FORBID_SOURCE')=='1':
 def guard(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   path=os.path.realpath(os.fsdecode(args[0]))
   forbidden=['/mnt/Data16T/Data/haichao/code/malecns-biolearning', '/mnt/Data16T/Data/haichao/code/AI_connectom']
   if any(path==old or path.startswith(old+'/') for old in forbidden):
    raise RuntimeError('Forbidden old-project dependency: '+path)
 sys.addaudithook(guard)
command=sys.argv.pop(1)
runpy.run_path(str(ROOT/'scripts'/(COMMANDS[command]+'.py')),run_name='__main__')
