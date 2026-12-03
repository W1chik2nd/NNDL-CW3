import pathlib,sys,time,nbformat,os,json
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
mode=sys.argv[1]; root=pathlib.Path.cwd(); dest=root.parent/mode;dest.mkdir(exist_ok=True)
kbase=root.parent/'kernel';spec=kbase/'kernels'/'cw3lab';spec.mkdir(parents=True,exist_ok=True);(spec/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'CW3 lab','language':'python'}));os.environ['JUPYTER_PATH']=str(kbase)
for path in sorted(root.glob('nb*.ipynb')):
 nb=nbformat.read(path,4)
 for c in nb.cells:
  if c.cell_type=='code':
   c.outputs=[];c.execution_count=None
   if mode=='full': c.source=c.source.replace('QUICK = True  # Submission target','QUICK = False  # Submission target')
 if mode=='full':
  if path.name.startswith('nb1'):
   nb.cells[26].source = '''for seed in C.FINAL_SEEDS:
    if not result_exists(depth=C.DEPTH_MAIN, alpha=C.ALPHA_BASELINE, lr=BASELINE_LR, seed=seed, epochs=C.EPOCHS_SENSITIVITY, width=C.WIDTH, tag=FINAL_TAG):
        train_one_run(C.DEPTH_MAIN, C.ALPHA_BASELINE, BASELINE_LR, seed, epochs=C.EPOCHS_SENSITIVITY, with_test=True, tag=FINAL_TAG)
''' + nb.cells[26].source
   nb.cells[20].source=nb.cells[20].source.replace('title="32-block baseline, α = 1/√2, lr = 0.002"','title=f"32-block baseline, α = 1/√2, lr = {BASELINE_LR:g}"')
  if path.name.startswith('nb2'):
   nb.cells[59].source = '''for epochs in (6,12):
    for lr in (0.002,0.005,0.01):
        if not result_exists(depth=C.DEPTH_MAIN, alpha=C.ALPHA_BASELINE, lr=lr, seed=0, epochs=epochs, width=C.WIDTH, tag=V2_PILOT_TAG):
            record = train_one_run(C.DEPTH_MAIN,C.ALPHA_BASELINE,lr,0,epochs=epochs,schedule=V2_SCHEDULE,save=False)
            record['protocol_sha256']=V2_PROTOCOL_SHA
            save_result(record,tag=V2_PILOT_TAG)
''' + nb.cells[59].source
   nb.cells[14].source+='\n' + "import json; from pathlib import Path; Path('../full/control_records.json').write_text(json.dumps(control_records,default=lambda x:x.tolist()))"
   nb.cells[33].source=nb.cells[33].source.replace('            similarities.append', '            np.savez_compressed(f"../full/jacobian_L{depth}_a{alpha:.4f}_s{seed}.npz", **metrics)\n            similarities.append')
  nb.cells.insert(0,nbformat.v4.new_markdown_cell('**School GPU replication.** Code-cell outputs below are from the new run. The original authors’ Markdown describes their earlier experiment.'))
 out=dest/path.name
 def saved(**kw):nbformat.write(nb,out)
 t=time.monotonic();print(mode,path.name,'started',flush=True)
 client=NotebookClient(nb,timeout=None,kernel_name='cw3lab',on_cell_complete=saved)
 try:client.execute(cwd=str(root))
 finally:nbformat.write(nb,out)
 print(mode,path.name,'wall_seconds',time.monotonic()-t,flush=True)
