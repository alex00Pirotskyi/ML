$('stability').replaceChildren();
for(const name of ['Strong','Mid','Soft']){
 const stats=replays.map(r=>r.stability?.[name.toLowerCase()]);
 row('stability',name+' score change',stats.map(s=>Number.isFinite(s?.jitter)?s.jitter.toFixed(2)+' pts':'—'));
 row('stability',name+' holds with gaps',stats.map(s=>pct(s?.dropouts)))
}
const decisions=models[1].changes_in_v12;
$('decisions').firstElementChild.textContent=decisions?
 'V12 vs V11.1 across '+decisions.valid.toLocaleString()+' valid electrode readings. '+
 decisions.score.toLocaleString()+' changed score, '+decisions.exact_zero.toLocaleString()+
 ' changed zero status, '+decisions.release.toLocaleString()+' changed sides of the release threshold (≤10) and '+
 decisions.active.toLocaleString()+' changed sides of the activity threshold (≥25).':'';
$('hold-poses').replaceChildren();
for(const effort of ['Strong','Mid','Soft']){
 for(const pose of ['horizontal','vertical','reverse']){
  const data=replays.map(r=>r.hold_poses?.[effort.toLowerCase()]?.[pose]);
  const sample=data[2];
  const counts=sample?' · '+sample.n+' hold'+(sample.n===1?'':'s')+' · '+sample.files+' file'+(sample.files===1?'':'s'):'';
  row('hold-poses',effort+' · '+pose+counts,data.map(s=>pct(s?.coverage)))
 }
}
const bent=Object.entries(models[2].bent_wrist||{});
$('bend-check').hidden=!bent.length;
$('bend-rows').replaceChildren();
const seconds=ms=>ms==null?'—':(ms/1000).toFixed(2)+' s';
for(const [name,s] of bent){
 row('bend-rows',name+(s.valid_ms<2000?' · short':''),[seconds(s.valid_ms),pct(s.any_25),pct(s.two_25),seconds(s.longest_two_25_ms)])
}
const longest=bent.filter(([,s])=>s.valid_ms>=2000).sort((a,b)=>b[1].longest_two_25_ms-a[1].longest_two_25_ms)[0];
$('bend-summary').textContent=longest&&longest[1].longest_two_25_ms>0?
 'Longest continuous activity on two or more channels was '+seconds(longest[1].longest_two_25_ms)+' in '+longest[0]+'.':'';
