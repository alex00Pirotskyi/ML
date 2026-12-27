const picker=$('zone-model');
function drawZones(){
 const model=models[picker.selectedIndex];
 const replay=replays[picker.selectedIndex],bands=replay.zones;
 const chart=$('zone-chart'),names=['Relaxed','Soft','Mid','Strong'],ranges=['0–24','25–49','50–74','75–100'];
 chart.replaceChildren();
 function cell(content,style){
  const item=document.createElement('div');
  item.className=style;item.textContent=content;chart.append(item);return item
 }
 cell('Cue','band-head');
 cell('Median','band-head');
 for(const [i,n] of names.entries())cell(n+'\n'+ranges[i],'band-head band-'+i);
 for(const [i,k] of ['relaxed','soft','mid','strong'].entries()){
  const item=i?bands?.[k]:model.relaxed;
  const cue=cell(names[i],'cue');
  if($('stability')){
   const sample=i?replay.groups?.[k]:model.exposure.quiet;
   if(sample?.files!=null){
    const count=document.createElement('small');
    const n=sample.n,files=sample.files;
    count.textContent=(i&&n!=null?n+' hold'+(n===1?'':'s')+' · ':'')+files+' file'+(files===1?'':'s');
    cue.append(count)
   }
  }
  cell(item?.median??'—','median');
  for(let j=0;j<4;j++){
   const rate=item?.fractions[j],tile=cell(pct(rate),'band-'+j+(i===j?' target':''));
   if(rate!=null)tile.style.setProperty('--fill',(rate*100)+'%');
   tile.title=names[i]+' cue · '+names[j]+' zone · '+pct(rate)
  }
 }
 $('zone-caption').textContent=hz+' Hz replay · Each file counts equally. Relaxed time comes from quiet recordings. Hold interiors exclude the first and last 300 ms.'
}
picker.onchange=drawZones;
drawZones();
