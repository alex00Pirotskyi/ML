const access=window.workstationLogin, $=id=>document.getElementById(id);
let watch, historyKey, active=false, failedPoll=false;
const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
function fail(e){$('error').textContent=e.message||String(e)}
async function request(path,data){
 const r=await fetch('/api/muscle-activity/{{api}}/'+path,{method:data?'POST':'GET',cache:'no-store',
 headers:{...access?.headers(),...(data?{'Content-Type':'application/json'}:{})},body:data?JSON.stringify(data):undefined});
 if(r.status===401)access?.required();
 if(!r.ok){const msg=(await r.json().catch(()=>({}))).detail;throw Error(typeof msg==='string'?msg:r.statusText)}
 return r
}
async function poll(){
 clearTimeout(watch);
 try{
  const state=await (await request('status')).json(),snap=state.snapshot,j=state.job;
  if(failedPoll){$('error').textContent='';failedPoll=false}
  const running=j.status==='running';
  $('snapshot').textContent=snap?(snap.recordings??'—').toLocaleString()+' recordings · '+snap.reviewed+' reviewed clips. Reuse this snapshot unless your recording files changed.':'No saved snapshot. Rebuild to extract PSD features and prepare labels before training.';
  $('run').classList.toggle('primary',!snap);$('train').classList.toggle('primary',!!snap);
  $('run').disabled=$('trials').disabled=running;$('train').disabled=!snap||running;
  const own=j.schema==='{{schema}}';
  $('job').textContent=(!running&&!own)?'':(!own?'Shared worker · ':'')+(j.stage||'')+(running&&j.total>1?' · '+j.done+' / '+j.total:'');
  $('job').className=['failed','interrupted'].includes(j.status)?'warn':'';
  $('progress').hidden=!running;$('progress').max=j.total||1;$('progress').value=j.done||0;
  if(running)watch=setTimeout(poll,2000);
  if(historyKey!==state.runs.join()){
   $('runs').replaceChildren(...state.runs.map(id=>new Option(id==='reference'?'Bundled {{version}} · 400 trials':id,id)));
   $('empty').hidden=!!state.runs.length;
   if(state.runs.length)await show();
   historyKey=state.runs.join()
  }
 }catch(e){failedPoll=true;fail(e);watch=setTimeout(poll,5000)}
}
async function start(action){
 if(active||!$('trials').reportValidity())return;
 active=true;$('error').textContent='';$('train').disabled=$('run').disabled=true;
 try{await request('jobs/'+action,{trials:$('trials').valueAsNumber})}catch(e){fail(e)}
 finally{active=false;await poll()}
}
$('run').onclick=()=>start('run');$('train').onclick=()=>start('train');$('runs').onchange=()=>show().catch(fail);
async function download(file){
 const blob=await (await request(runPath()+file)).blob();
 if(file==='LP_ACTIVITY.h'&&!validHeader(await blob.text()))throw Error('Unexpected header. Download stopped.');
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=file;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000)
}
for(const [id,file] of Object.entries({header:'LP_ACTIVITY.h',report:'report.json',study:'trials.json',selection:'selection.json',rfe:'rfe_report.json'}))
 $(id).onclick=()=>download(file).catch(fail);
