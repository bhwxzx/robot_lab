import importlib.abc,importlib.machinery,sys,subprocess,hashlib
from pathlib import Path
class TrainingConfig(importlib.abc.MetaPathFinder,importlib.abc.Loader):
 def find_spec(self,fullname,path,target=None):
  if fullname=='robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.flat_env_cfg':
   self.path=Path.cwd()/'source/robot_lab'/Path(*fullname.split('.')).with_suffix('.py')
   spec=importlib.machinery.ModuleSpec(fullname,self,origin=str(self.path));spec.has_location=True;return spec
 def create_module(self,spec):return None
 def exec_module(self,module):
  data=subprocess.check_output(['git','show','63b37f8d796731722e5923d8759f38fc91cceb16:'+str(self.path.relative_to(Path.cwd()))])
  assert subprocess.check_output(['git','hash-object','--stdin'],input=data).decode().strip().startswith('aaf556e140b6c67046275c969b9a3bcb0f250d36')
  exec(compile(data,str(self.path),'exec'),module.__dict__)
sys.meta_path.insert(0,TrainingConfig())
