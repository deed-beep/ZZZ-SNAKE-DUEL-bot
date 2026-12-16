import ast,sys,importlib.abc,importlib.util
from pathlib import Path
from source_hooks import patch_runtime_source
class Clean(ast.NodeTransformer):
    def visit_If(self,node):
        condition=ast.unparse(node.test)
        if condition in ('args.save_frames',) or 'args.save_blind' in condition:return None
        return self.generic_visit(node)
    def visit_Expr(self,node):
        if isinstance(node.value,ast.Call):
            f=ast.unparse(node.value.func)
            if f=='print' or f.endswith('.tofile'):return None
            if f in ('diagnostics.submit',) or f.endswith(('._timed_events.append','.scheduled_events.append','.resource_escape_events.append','.rearm_events.append')):return None
        return self.generic_visit(node)
    def visit_Assign(self,node):
        if isinstance(node.value,ast.Call) and ast.unparse(node.value.func).endswith('.virtual_readback'):
            node.value=ast.Constant(None)
        return self.generic_visit(node)
    def visit_Call(self,node):
        self.generic_visit(node)
        if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id in ('cv2','_cv2') and node.func.attr in ('imread','imwrite'):
            node.func.value=ast.Name(id='_image_io',ctx=ast.Load())
        return node

def make_valid(tree):
    for n in ast.walk(tree):
        for key in ('body','handlers'):
            value=getattr(n,key,None)
            if key=='body' and isinstance(value,list) and not value:value.append(ast.Pass())
    ast.fix_missing_locations(tree)
    return tree
class Loader(importlib.abc.SourceLoader):
 def __init__(self,name,path):self.name=name;self.path=path
 def get_filename(self,name):return str(self.path)
 def get_data(self,path):return Path(path).read_bytes()
 def source_to_code(self,data,path,**kwargs):
  text=data.decode('utf-8-sig').replace('\r\n','\n')
  if self.name=='bot':text=patch_runtime_source('bot',text)
  tree=make_valid(Clean().visit(ast.parse(text,filename=path)))
  i=1 if ast.get_docstring(tree) else 0
  while i<len(tree.body) and isinstance(tree.body[i],ast.ImportFrom) and tree.body[i].module=='__future__':i+=1
  tree.body.insert(i,ast.Import(names=[ast.alias(name='app_image_io',asname='_image_io')]))
  return compile(make_valid(tree),path,'exec',dont_inherit=True)
class Finder(importlib.abc.MetaPathFinder):
 def __init__(self,engine):self.engine=Path(engine)
 def find_spec(self,name,path=None,target=None):
  if '.' in name:return None
  p=self.engine/(name+'.py')
  return importlib.util.spec_from_loader(name,Loader(name,p)) if p.is_file() else None
def install(engine):sys.meta_path.insert(0,Finder(engine))
