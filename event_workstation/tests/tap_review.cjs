// Exercise the actual browser code for sample selection and keyboard handling.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync("event_workstation/tap_review.html", "utf8");
const source = html.split("<script>")[1].split("</script>")[0];
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
assert.equal(ids.length, new Set(ids).size);
for (const [, id] of source.matchAll(/\$\('([^']+)'\)/g)) assert(ids.includes(id), id);
const hooks = {}, clicks = [];
const nodes = Object.fromEntries(ids.map(id => [id, {
  id, click() {clicks.push(id)}, value: "", hidden: false, checkValidity: () => true,
}]));
const ctx = vm.createContext({
  crypto: require("node:crypto").webcrypto, setInterval() {}, window: {addEventListener() {}},
  document: {getElementById: id => nodes[id], addEventListener: (k, fn) => hooks[k] = fn},
});
vm.runInContext(source, ctx);
const run = code => vm.runInContext(code, ctx);
run(`
  wave={events:[{lo:2,hi:7,left:3,right:5,row:4},{lo:9,hi:15,left:10,right:13,row:11}],
        pending:[11,4], t:Array(80).fill(0)};
  select=e=>{target=e};
  $('queueMode').value='priority';
  point(7);
`);
const selection=()=>Array.from(run("[target.lo,target.hi,target.left,target.right,target.row]"));
assert.deepEqual(selection(), [2,7,5,7,7]);
assert.deepEqual(Array.from(run("options().map(e=>e.row)")), [11,4]);
run("mark(6,3)");
assert.deepEqual(selection(), [2,7,3,6,4]);
run("mark(6,10)");
assert.match(nodes.reviewError.textContent, /one contact/);
assert.deepEqual(selection(), [2,7,3,6,4]);
run("mark(18,29)");
assert.match(nodes.reviewError.textContent, /nine/);
run("mark(18,22)");
assert.deepEqual(selection(), [18,22,18,22,20]);
const hit=(key,tagName="BODY",repeat=false)=>hooks.keydown({key,target:{tagName},repeat,preventDefault(){}});
for (const key of ["1","2","3","4","Z","S","Enter","F"]) hit(key);
hit("1","INPUT");hit("2","BODY",true);
assert.deepEqual(clicks, ["tap","notTap","unsure","sameTap","undo","split","skip","fullscreen"]);
const warning=run('coverage({ref:100,strict_four_available:75,strict_four_pass:60},.95)');
assert.match(warning,/75 of 100/);
assert.match(warning,/80.0% of those taps/);
assert.match(warning,/unreachable/);
assert.doesNotMatch(run('coverage({ref:100,strict_four_available:95,strict_four_pass:60},.95)'),/unreachable/);
assert.doesNotMatch(run('coverage({ref:10,strict_four_available:0,strict_four_pass:0},.95)'),/NaN|Infinity/);
const checks=run(`exposureRows({by_kind:{
  finger:{fp:0,fp_min:0,observed_fraction:.21},
  fist:{fp:2,fp_min:4,observed_fraction:.55},
  hand:{fp:1,fp_min:1,observed_fraction:.80},
  arm:{total_minutes:1,fp_min:null,observed_fraction:0}
}},{finger:1,fist:1,hand:1,other:1})`);
assert.deepEqual(Array.from(checks,row=>row.at(-1)),['Sparse','High · sparse','Pass','No exposure']);
const saved=run(`auditData({id:'a',folder:'/private',report:{selflearn_run:'b',selected_models:[
  {rank:1,training_info:{path:'private'}},{rank:2}
]}},{run:'c'},{run:'b',final_run:'other'})`);
assert.equal(saved.models.length,2);
assert.equal(saved.comparison,null);
assert.equal(saved.teacher_negative_clicks,null);
assert.doesNotMatch(JSON.stringify(saved),/private/);
const proposal='{lo:0,hi:5,left:1,right:3,row:2}';
assert.match(run('preview('+proposal+',[1100,1104,1108,1112,1116,1120])'),/^TAP keeps 3 samples · 3 excluded at the edges$/);
assert.match(run('preview('+proposal+',[1100,1104,1108,1120,1124,1128])'),/Sparse log/);
assert.match(run('preview('+proposal+',[1100,1104,1108,1108,1112,1116])'),/Sparse log/);
assert.match(run('preview('+proposal+',[0,4,8,12,16,20])'),/warm-up/);
run(`selectionTable({winner:{}},'nominal')`);
assert.equal(nodes.selection.hidden,true);
assert.match(nodes.rankNote.textContent,/Earlier run/);
const data=run(`
 const metrics={matched:7,available:10,references:30,recall:.7,by_kind:{},false_clicks:1,
    observed_minutes:{finger:1},fp:{finger:1},rejected_clicks:0};
 const first={family:'XGBoost',trial:10,f1:.92,event:{nominal:metrics}};
 const policy={folds:[1,2,3],reference:{...first,trial:12},tested:7,eligible:2,protected:['finger','fist','hand','band'],
   f1_margin:.015,recall_margin:.02};
 const report={winner:{event_selection:first},event_search:policy};
 let cells;
 table=(id,header,rows)=>{cells=rows};
 selectionTable(report,'nominal');
 auditData({id:'example',report},null,null)
`);
assert.equal(nodes.selection.hidden,false);
assert.match(nodes.selectionNote.textContent,/7 hits on 10 observable contacts out of 30/);
assert.equal(run('cells.length'),2);
assert.equal(run('cells[0][8]'),'—');
assert.equal(data.event_search.reference.trial,12);
assert.equal(data.models[0].event_selection.trial,10);
console.log("Binary contact selection, edit boundaries, keyboard and saved report checks passed");

// Navigation must never turn a focused link into a skip or cancel an in-flight edit.
const beforeNavigation=clicks.length;
hit("Enter","A");
assert.equal(clicks.length,beforeNavigation);
async function checkNavigation(){
  const calls=[];
  ctx.window.location={assign:href=>calls.push(href)};
  ctx.logRequest=path=>calls.push(path);
  run(`reserved={sha:'first'};api=async path=>logRequest(path)`);
  let intercepted=0;
  const link={target:{closest:()=>({href:"/fit-check"})},button:0,preventDefault(){intercepted++}};
  hooks.click({...link,ctrlKey:true});
  assert.equal(intercepted,0);
  const save=run(`action(async()=>{await Promise.resolve();logRequest('saved')})`);
  hooks.click(link);
  assert.equal(intercepted,1);
  assert.deepEqual(calls,[]);
  await save;
  assert.deepEqual(calls,["saved","release","/fit-check"]);
  assert.equal(run("reserved"),null);
  calls.length=0;
  run("reserved={sha:'second'}");
  const failure=run("action(async()=>{throw Error('Save failed')})");
  hooks.click(link);
  await failure;
  assert.deepEqual(calls,[]);
  assert.equal(run("reserved.sha"),"second");
  assert.equal(run("requestedPage"),null);
  console.log("Trainer navigation waits for saves and releases the TAP recording");
}
checkNavigation().catch(error=>{console.error(error);process.exitCode=1});
