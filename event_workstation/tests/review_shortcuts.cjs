// Exercise the actual browser shortcut handler without loading the full UI.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('event_workstation/index.html','utf8');
const src = html.slice(html.indexOf('function reviewShortcut(e){'),html.indexOf("document.addEventListener('keydown',reviewShortcut)"));
assert.ok(src.startsWith('function reviewShortcut'));
let actions=[],mode='smart';
const buttons={};
for(const id of ['tap','notTap','unsure','undo','evidence','labels','finishFile','app','reviewPage']){
  buttons[id]={disabled:false,classList:{contains:()=>false},click:()=>actions.push(id)};
}
const document={activeElement:{tagName:'BODY'}};
const ctx=vm.createContext({token:'test',sessionId:'test',document,$:id=>buttons[id],goldMode:()=>mode==='smart'});
vm.runInContext(src,ctx);
function press(key,extras={}){
 let prevented=false;
 ctx.reviewShortcut({key,preventDefault(){prevented=true},...extras});
 return prevented;
}
assert.equal(press('Enter'),true);assert.deepEqual(actions,['finishFile']);
document.activeElement={tagName:'BUTTON',closest:()=>({})};
assert.equal(press('1'),true);assert.equal(press('2'),true);assert.equal(press('3'),true);assert.equal(press('Z'),true);assert.equal(press('Enter'),true);
assert.deepEqual(actions,['finishFile','tap','notTap','unsure','undo','finishFile']);
buttons.finishFile.disabled=true;assert.equal(press('Enter'),false);
buttons.finishFile.disabled=false;mode='audit';assert.equal(press('Enter'),false);
mode='smart';document.activeElement={tagName:'INPUT'};assert.equal(press('Enter'),false);
document.activeElement={tagName:'BUTTON',closest:()=>null};assert.equal(press('Enter'),false);
document.activeElement={tagName:'BODY'};assert.equal(press('Enter',{repeat:true}),false);
assert.equal(press('Enter',{ctrlKey:true}),false);assert.equal(actions.length,6);
console.log('Review shortcut checks passed');
