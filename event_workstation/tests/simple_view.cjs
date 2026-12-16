const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const html=fs.readFileSync('event_workstation/simple.html','utf8');
const start=html.indexOf('function sampleWindow(');
const end=html.indexOf('function setView(',start);
assert(start>=0&&end>start);
const fn=vm.runInNewContext(html.slice(start,end)+';sampleWindow');
const range=(n,center,count)=>Array.from(fn(n,center,count));
assert.deepEqual(range(1000,500,128),[437,564]);
assert.deepEqual(range(1000,0,64),[0,63]);
assert.deepEqual(range(1000,999,64),[936,999]);
assert.deepEqual(range(12,8,128),[0,11]);
assert.deepEqual(range(1000,500,0),[0,999]);
assert.deepEqual(range(1,0,64),[0,0]);
assert.ok(html.includes('id="unsure"'));
assert.ok(html.includes("$('unsure').onclick=()=>saveReview(-1)"));
assert.ok(html.includes("'3':'unsure'"));
assert.ok(html.includes("['tap','notTap','unsure']"));
assert.ok(html.includes('id="finalEval"'));
assert.ok(html.includes("Run final holdout (one-shot)"));
assert.ok(html.includes("api('final-eval'"));
console.log('One-shot final holdout control passed');

console.log('Explicit UNSURE review control passed');

console.log('Sample viewport controls passed');


// Simulate a browser resetting the DOM select during a new recording.
// The saved in-memory preference must remain the source of truth.
const prefStart=html.indexOf('function setViewPreference(');
const prefEnd=html.indexOf('try{token=sessionStorage',prefStart);
const setStart=html.indexOf('function setView(center)');
const setEnd=html.indexOf('function clearScore(',setStart);
assert(prefStart>=0&&prefEnd>prefStart&&setStart>=0&&setEnd>setStart);
const result=vm.runInNewContext(`
let visibleSamples=160,individualChannels=false,viewCenter=0,lo=0,hi=0;
const VALID_SAMPLE_COUNTS=[0,32,64,128,160,256,512,1024,2048];
const nodes={sampleCount:{value:'160'},showChannels:{checked:false},detail:{classList:{toggle(){}}},windowInfo:{}};
const $=id=>nodes[id];const num=x=>String(x);
let wave={t:Array.from({length:1000},(_,i)=>i*4.4)};
`+html.slice(prefStart,prefEnd)+html.slice(start,end)+html.slice(setStart,setEnd)+`
setViewPreference(512,true);
setView(500);
const a=[visibleSamples,hi-lo+1,nodes.sampleCount.value,nodes.showChannels.checked];
nodes.sampleCount.value='160';nodes.showChannels.checked=false;
setView(700);
const b=[visibleSamples,hi-lo+1,nodes.sampleCount.value,nodes.showChannels.checked];
wave={t:[0,4,9]};setView(1);
const c=[visibleSamples,hi-lo+1,nodes.sampleCount.value];
wave={t:Array.from({length:1000},(_,i)=>i*4.4)};setView(0);
const d=[visibleSamples,hi-lo+1,nodes.sampleCount.value];
JSON.stringify([a,b,c,d])
`);
assert.deepEqual(JSON.parse(result),[[512,512,'512',true],[512,512,'512',true],[512,3,'512'],[512,512,'512']]);
console.log('Persistent viewport preference passed');

const dotStart=html.indexOf('function adjacentDot(');
const dotEnd=html.indexOf('function moveDot(',dotStart);
assert(dotStart>=0&&dotEnd>dotStart);
const adjacent=vm.runInNewContext(html.slice(dotStart,dotEnd)+';adjacentDot');
const dots=[{row:20,lo:18,hi:22,label:1},{row:7,lo:5,hi:9,label:-1},{row:40,lo:38,hi:41,label:0}];
assert.equal(adjacent(dots,dots[1],7,1),dots[0]);
assert.equal(adjacent(dots,dots[0],20,1),dots[2]);
assert.equal(adjacent(dots,dots[2],40,-1),dots[0]);
assert.equal(adjacent(dots,dots[1],7,-1),null);
assert.equal(adjacent(dots,dots[2],40,1),null);
assert.equal(adjacent(dots,null,15,-1),dots[1]);
assert.equal(adjacent(dots,null,15,1),dots[0]);
assert.equal(adjacent([],null,0,1),null);
console.log('Chronological dot navigation passed');
