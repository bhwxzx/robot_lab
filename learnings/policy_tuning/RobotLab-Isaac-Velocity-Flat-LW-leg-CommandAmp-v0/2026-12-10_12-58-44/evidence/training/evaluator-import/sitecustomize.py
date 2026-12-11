import importlib.abc,importlib.machinery,sys,subprocess,hashlib
from pathlib import Path
class TrainingConfig(importlib.abc.MetaPathFinder,importlib.abc.Loader):
 def find_spec(self,fullname,path,target=None):
  if fullname=='robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.flat_env_cfg':
   self.path=Path.cwd()/'source/robot_lab'/Path(*fullname.split('.')).with_suffix('.py')
   spec=importlib.machinery.ModuleSpec(fullname,self,origin=str(self.path));spec.has_location=True;return spec
 def create_module(self,spec):return None
 def exec_module(self,module):
  data=subprocess.check_output(['git','show','d64709b7bd7cb4b35a6d123d24b8033e7b41f779:'+str(self.path.relative_to(Path.cwd()))])
  assert subprocess.check_output(['git','hash-object','--stdin'],input=data).decode().strip().startswith('c738739d91f759b3324a32d611c5c964dc6e2cbf')
  exec(compile(data,str(self.path),'exec'),module.__dict__)
sys.meta_path.insert(0,TrainingConfig())
