export const MODEL_REGISTRY=Object.freeze([
  {id:'codex',name:'Codex',backbone:'gpt-6.1-sol',color:'#176c54'},
  {id:'finmem',name:'FinMem',backbone:'gpt-4.1-mini',color:'#a3772e'},
  {id:'moira',name:'MOIRA',backbone:'gpt-4.1-mini',color:'#527c9c'},
  {id:'moira2-top1',name:'SPR-1',backbone:'gpt-4.1-mini',color:'#7e619b'},
  {id:'moira2-top3',name:'SPR-3',backbone:'gpt-4.1-mini',color:'#ce7656'},
  {id:'moira2-top5',name:'SPR-5',backbone:'gpt-4.1-mini',color:'#61734b'},
  {id:'frozen-top5',name:'FP-5 (Frozen Policy)',backbone:'gpt-4.1-mini',color:'#ad416c'},
  {id:'spr5-mini',name:'SPR-5 Mini',backbone:'gpt-5.4-mini',color:'#008c99'},
  {id:'spr5-nano',name:'SPR-5 Nano',backbone:'gpt-5.4-nano',color:'#8c551e'}
]);
const IDS=MODEL_REGISTRY.slice(0,7).map(model=>model.id),BY_ID=new Map(MODEL_REGISTRY.map(model=>[model.id,model]));
const BENCHMARKS=[
  {id:'sp500',name:'S&P 500',backbone:'Price index',color:'#164bb0',dash:'10 4'},
  {id:'equal_weight',name:'Equal Weight (10)',backbone:'Buy and hold · Mean log return',color:'#a41961',dash:'4 4'}
];
const COMPARISONS=new Map(BENCHMARKS.map(item=>[item.id,item]));
const RANK_ORDER=[...MODEL_REGISTRY.map(m=>m.id),...COMPARISONS.keys()];
export const PERIOD=Object.freeze({start:'2026-11-02T09:30:00-05:00',last_release:'2027-10-29T15:30:00-04:00',final_settlement:'2027-11-01T10:30:00-04:00'});
export const feedUrl=new URL('state.json',import.meta.url).href;
const STATUSES=['scheduled','live','pending','finished'];
const COVERAGE=['complete','partial','unavailable'];
const fail=message=>{throw new Error(message)};
function keys(value,required,optional=[]){if(!value||typeof value!=='object'||Array.isArray(value)||required.some(key=>!Object.hasOwn(value,key))||Object.keys(value).some(key=>![...required,...optional].includes(key)))fail('Invalid public aggregate fields')}
function text(value,max=500){if(typeof value!=='string'||!value.trim()||value.length>max)fail('Invalid public label')}
function count(value){if(!Number.isSafeInteger(value)||value<0)fail('Invalid verified count')}
function number(value){if(typeof value!=='number'||!Number.isFinite(value))fail('Invalid finite metric')}
export function timestamp(value){if(typeof value!=='string'||!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/.test(value)||!Number.isFinite(Date.parse(value)))fail('Timezone-aware timestamp required');return Date.parse(value)}
function sameModels(rows,ids){if(rows.length!==ids.length||new Set(rows.map(row=>row.model_id)).size!==ids.length||rows.some(row=>!ids.includes(row.model_id)))fail('All seven distinct registered models are required')}
function near(a,b){return Math.abs(a-b)<=1e-8*Math.max(1,Math.abs(a),Math.abs(b))}
export function metrics(points){const returns=points.slice(1).map((point,i)=>point.equity/points[i].equity-1),mean=returns.reduce((a,b)=>a+b,0)/returns.length;const variance=returns.length>1?returns.reduce((sum,value)=>sum+(value-mean)**2,0)/(returns.length-1):0,deviation=Math.sqrt(variance),scale=Math.max(0,...returns.map(Math.abs));let peak=1,drawdown=0;for(const point of points){peak=Math.max(peak,point.equity);drawdown=Math.max(drawdown,1-point.equity/peak)}return {cumulative_return:points.at(-1).equity-1,sharpe_ratio:deviation>Math.max(1e-15,scale*1e-12)?mean/deviation:null,max_drawdown:drawdown}}
const tradingDate=new Intl.DateTimeFormat('en-CA',{timeZone:'America/New_York',year:'numeric',month:'2-digit',day:'2-digit'});
const tradingDay=at=>tradingDate.format(timestamp(at));
function dailyMetrics(points,days){
  const result=metrics(points);
  const excess=[];
  let previous=1;
  for(let i=1;i<points.length;i++){
    if(days[i]===days[i+1])continue;
    excess.push(points[i].equity/previous-(1+riskFreeRate)**(1/252));
    previous=points[i].equity;
  }
  const mean=excess.reduce((a,b)=>a+b,0)/excess.length;
  const sd=excess.length>1?Math.sqrt(excess.reduce((a,b)=>a+(b-mean)**2,0)/(excess.length-1)):0;
  result.sharpe_ratio=sd>1e-14?mean*Math.sqrt(252)/sd:null;
  return result;
}
// Benchmarks share the settlement clock across every sizing and fee selection.
function comparisonWindow(paths,start,length){
  if(!paths)return undefined;
  const result={};
  for(const {id} of BENCHMARKS){
    const path=paths[id],initial=path[start];
    result[id]=path.slice(start,start+length).map(v=>v==null||initial==null?null:v/initial);
  }
  return result;
}
function validateBenchmarks(paths,length,initial){
  keys(paths,[...COMPARISONS.keys()]);
  for(const curve of Object.values(paths)){
    if(!Array.isArray(curve)||curve.length!==length||
       curve.some(v=>v!==null&&(!Number.isFinite(v)||v<=0))||
       (initial&&curve[0]!==1&&curve.some(v=>v!==null)))fail('Invalid benchmark path');
  }
}
function baseCost(state,week,safe,bps){
  const alt=safe==='equal'?state.no_beta:safe?state.beta_fallback:null;
  const base=alt?(week?alt.weeks[week.week_id]:alt.all_time):(week||state.all_time);
  if(!base.completed_rounds)return base;
  const start=week&&base.timestamps?state.all_time.timestamps.indexOf(base.timestamps[0]):0;
  const benchmarks=comparisonWindow(state.benchmarks,start,base.completed_rounds+1);
  if(!bps)return benchmarks?{...base,benchmarks}:base;
  const paths=state.cost_paths[bps][safe==='equal'?'equal':safe?'fallback':'raw'];
  const days=base.timestamps.map(tradingDay);
  const series=IDS.map(model_id=>{
    const curve=paths[model_id];
    return {model_id,points:days.map((_,step)=>({step,equity:curve[start+step]/curve[start]}))};
  });
  const rows=series.map(({model_id,points})=>({model_id,...dailyMetrics(points,days)}));
  return {...base,series,rows,benchmarks};
}
function baseClosing(state,week,safe,bps){
  const board=state.closing_board;
  if(!board)return state.cost_paths?{completed_rounds:0,rows:[]}:costView(state,week,safe,bps);
  const curves=board.paths[safe==='equal'?'equal':safe?'fallback':'raw'][bps];
  const ids=board.dates.map((_,i)=>i).filter(i=>!week||
    (timestamp(board.dates[i])>=timestamp(week.start)&&timestamp(board.dates[i])<timestamp(week.end)));
  if(!ids.length)return {completed_rounds:0,rows:[]};
  const dailyPaths={...curves,...board.benchmarks};
  const rows=Object.keys(dailyPaths).map(model_id=>{
    const path=dailyPaths[model_id],initial=ids[0]?path[ids[0]-1]:1;
    if(initial==null||ids.some(i=>path[i]==null)){
      return {model_id,cumulative_return:null,sharpe_ratio:null,max_drawdown:null};
    }
    const points=[{equity:1},...ids.map(i=>({equity:path[i]/initial}))];
    return {model_id,...dailyMetrics(points,[null,...ids])};
  });
  return {completed_rounds:ids.length,rows,through:board.dates[ids.at(-1)]};
}
export function validateView(view,annual=false,ids=IDS){
  keys(view,['completed_rounds','rows','series'],['timestamps']);count(view.completed_rounds);
  if(view.timestamps!==undefined){if(!Array.isArray(view.timestamps)||view.timestamps.length!==(view.completed_rounds?view.completed_rounds+1:0))fail('One actual date per equity point required');let previous=-Infinity;for(const value of view.timestamps){const at=timestamp(value);if(at<=previous||at<timestamp(PERIOD.start)||at>timestamp(PERIOD.final_settlement))fail('Actual settlement dates must increase within the evaluation period');previous=at}}
  if(!Array.isArray(view.rows)||!Array.isArray(view.series))fail('Verified rows and paths required');
  if(view.completed_rounds===0){if(view.rows.length||view.series.length)fail('No returns before verified settlement');return view}
  sameModels(view.rows,ids);sameModels(view.series,ids);
  for(const row of view.rows){keys(row,['model_id','cumulative_return','sharpe_ratio','max_drawdown']);number(row.cumulative_return);number(row.max_drawdown);if(row.cumulative_return<=-1||row.max_drawdown<0||row.max_drawdown>=1)fail('Invalid return or nonnegative drawdown');if(row.sharpe_ratio!==null)number(row.sharpe_ratio)}
  const days=annual?view.timestamps.map(tradingDay):null;
  for(const series of view.series){keys(series,['model_id','points']);if(!Array.isArray(series.points)||series.points.length!==view.completed_rounds+1)fail('Each completed interval needs an equity point');for(const [i,point]of series.points.entries()){keys(point,['step','equity']);if(point.step!==i)fail('Consecutive local settlement steps required');number(point.equity);if(point.equity<=0||(i===0&&point.equity!==1))fail('Every view starts at equity one')};const actual=annual?dailyMetrics(series.points,days):metrics(series.points),row=view.rows.find(row=>row.model_id===series.model_id);for(const field of ['cumulative_return','max_drawdown'])if(!near(row[field],actual[field]))fail('Metrics differ from the published aggregate path');if((actual.sharpe_ratio===null)!==(row.sharpe_ratio===null)||(actual.sharpe_ratio!==null&&!near(actual.sharpe_ratio,row.sharpe_ratio)))fail('Sharpe differs from completed interval returns')}
  return view;
}
const additionalIDs=['spr5-mini','spr5-nano'];
function validateAdditional(state){
  const data=state.additional;
  if(!data)return;
  keys(data,['timestamps','closed','paths','weekly']);
  const times=data.timestamps, original=state.all_time.timestamps;
  if(!Array.isArray(times)||times.length<2||times.length>original.length||times[0]!=='2026-12-28T10:30:00-05:00'||times[1]!=='2026-12-28T11:30:00-05:00'||times.some((t,i)=>original[original.length-times.length+i]!==t))fail('Inconsistent start of new agents');
  count(data.closed);
  const close=state.closing_board?.dates.at(-1);
  if(data.closed!==(close?Math.max(0,times.findLastIndex(t=>timestamp(t)<=timestamp(close))):0))fail('Incorrect agent close');
  keys(data.paths,['raw','equal','fallback']);
  for(const mode of Object.values(data.paths)){
    keys(mode,['0','1','4','8','15']);
    for(const group of Object.values(mode)){
      keys(group,additionalIDs);
      for(const path of Object.values(group)){
        if(!Array.isArray(path)||path.length!==times.length||path[0]!==1||path.some(x=>!Number.isFinite(x)||x<=0))fail('Invalid new agent NAV');
      }
    }
  }
  keys(data.weekly,[],state.weeks.map(w=>w.week_id));
  for(const rows of Object.values(data.weekly))validateDistributions(rows,additionalIDs);
}
function added(state,week,safe,bps,closing){
  const data=state.additional;
  if(!data)return [];
  const t=data.timestamps;
  const selected=t.map((_,i)=>i).filter(i=>i>0&&(!week||(timestamp(t[i])>=timestamp(week.start)&&timestamp(t[i])<timestamp(week.end))));
  if(!selected.length)return [];
  const ids=closing?selected.filter(i=>i<=data.closed&&(i===data.closed||tradingDay(t[i])!==tradingDay(t[i+1]))):selected;
  const paths=data.paths[safe==='equal'?'equal':safe?'fallback':'raw'][bps];
  const origin=selected[0]-1;
  const offset=state.all_time.timestamps.length-t.length-(week?state.all_time.timestamps.indexOf(week.timestamps[0]):0);
  return additionalIDs.map(model_id=>{
    if(!ids.length)return {model_id,cumulative_return:null,max_drawdown:null,sharpe_ratio:null};
    const indices=[origin,...ids],points=indices.map(i=>({step:i+offset,equity:paths[model_id][i]/paths[model_id][origin]}));
    return closing?{model_id,...dailyMetrics(points,indices.map(i=>tradingDay(t[i])))}:{model_id,points};
  });
}
export function costView(state,week,safe,bps){
  const view=baseCost(state,week,safe,bps);
  const more=added(state,week,safe,bps,false);
  if(!more.length)return view;
  return {...view,series:[...view.series,...more],rows:[...view.rows,...more.map(({model_id,points})=>({model_id,...dailyMetrics(points,points.map(p=>tradingDay(view.timestamps[p.step])))}))]};
}
export function closingView(state,week,safe,bps){
  const view=baseClosing(state,week,safe,bps);
  const more=added(state,week,safe,bps,true);
  if(!more.length)return view;
  const rows=view.rows?.length?view.rows:[...IDS,...COMPARISONS.keys()].map(model_id=>({model_id,cumulative_return:null,max_drawdown:null,sharpe_ratio:null}));
  return {...view,rows:[...rows,...more]};
}

export function validateState(state){
  keys(state,['schema','status','timezone','updated_at','period','next_release','all_time','weeks'],['data_status','settlement_published_at','beta_fallback','no_beta','cost_paths','closing_board','benchmarks','additional']);
  if(state.schema!=='moira.live-testing.website/1'||!STATUSES.includes(state.status)||state.timezone!=='America/New_York')fail('Wrong public feed protocol');
  keys(state.period,Object.keys(PERIOD));for(const field of Object.keys(PERIOD))if(state.period[field]!==PERIOD[field])fail('Evaluation period changed');
  // Pre-baseline standalone projections have six rows and no scenario paths.
  const ids=!state.cost_paths && state.all_time.rows.length===6 ? IDS.slice(0,6) : IDS;
  if(state.updated_at!==null)timestamp(state.updated_at);validateView(state.all_time,!!state.cost_paths,ids);if(state.all_time.completed_rounds&&state.updated_at===null)fail('Verified results require a publication timestamp');
  if(state.next_release!==null){keys(state.next_release,['timestamp','session_label','note']);const at=timestamp(state.next_release.timestamp);if(at<timestamp(PERIOD.start)||at>timestamp(PERIOD.last_release))fail('Next release outside evaluation period');text(state.next_release.session_label);text(state.next_release.note,1500)}
  if(!Array.isArray(state.weeks))fail('Weekly views required');const weekIds=new Set();let total=0;
  for(const week of state.weeks){keys(week,['week_id','label','start','end','completed_rounds','rows','series'],['distributions','timestamps']);if(typeof week.week_id!=='string'||!/^\d{4}-W\d{2}$/.test(week.week_id)||weekIds.has(week.week_id))fail('Unique calendar week required');weekIds.add(week.week_id);text(week.label,100);if(timestamp(week.start)>=timestamp(week.end))fail('Invalid reporting week');if(timestamp(week.start)<timestamp('2026-11-02T00:00:00-05:00')||timestamp(week.start)>timestamp(PERIOD.final_settlement))fail('Reporting week outside evaluation period');validateView({completed_rounds:week.completed_rounds,rows:week.rows,series:week.series,...(week.timestamps!==undefined?{timestamps:week.timestamps}:{})},!!state.cost_paths,ids);validateDistributions(week.distributions,ids);total+=week.completed_rounds}
  if(total!==state.all_time.completed_rounds)fail('Weekly settlements must cover the all-time record');
  if(state.all_time.timestamps!==undefined){let offset=0;for(const week of state.weeks){if(!week.completed_rounds)continue;const dates=week.timestamps;if(!dates||dates.some((at,i)=>timestamp(at)!==timestamp(state.all_time.timestamps[offset+i])))fail('Weekly dates must match the same all-time settlement intervals');if(dates.slice(1).some(at=>timestamp(at)<timestamp(week.start)||timestamp(at)>=timestamp(week.end)))fail('Weekly settlements must use their actual New York exit week');offset+=week.completed_rounds}if(state.all_time.timestamps.some(at=>timestamp(at)>timestamp(state.updated_at)))fail('Future settlement dates cannot be published')}else if(state.weeks.some(week=>week.timestamps?.length))fail('Weekly dates require the shared all-time timeline');
  for(const alt of [state.beta_fallback,state.no_beta]){
    if(alt===undefined)continue;
    keys(alt,['all_time','weeks']);keys(alt.weeks,[...weekIds]);
    function checkPair(base,hedged){
      validateView(hedged,!!state.cost_paths,ids);
      if(base.completed_rounds!==hedged.completed_rounds||JSON.stringify(base.timestamps)!==JSON.stringify(hedged.timestamps))fail('Beta views must share one settlement timeline');
    }
    checkPair(state.all_time,alt.all_time);
    for(const week of state.weeks)checkPair(week,alt.weeks[week.week_id]);
  }
  if(state.cost_paths!==undefined){
    if(!state.beta_fallback||!state.no_beta)fail('Missing Beta results');
    keys(state.cost_paths,['1','4','8','15']);
    for(const scenarios of Object.values(state.cost_paths)){
      keys(scenarios,['raw','fallback','equal']);
      for(const curves of Object.values(scenarios)){
        keys(curves,IDS);
        for(const curve of Object.values(curves)){
          if(!Array.isArray(curve)||curve.length!==total+1||curve[0]!==1||curve.some(v=>!Number.isFinite(v)||v<=0))fail('Invalid net equity path');
        }
      }
    }
  }
  if(state.benchmarks!==undefined){
    if(!total||!state.all_time.timestamps)fail('Missing benchmark timeline');
    validateBenchmarks(state.benchmarks,total+1,true);
  }
  if(state.closing_board!==undefined){
    const {dates,paths}=state.closing_board;
    keys(state.closing_board,['dates','paths'],['benchmarks']);keys(paths,['raw','fallback','equal']);
    if(!Array.isArray(dates)||!dates.length||dates.length>total)fail('Missing daily closes');
    if(state.benchmarks!==undefined||state.closing_board.benchmarks!==undefined){
      if(!state.benchmarks)fail('Missing live benchmarks');
      validateBenchmarks(state.closing_board.benchmarks,dates.length,false);
    }
    const days=new Set(state.all_time.timestamps.slice(1).map(tradingDay));
    for(const [i,d] of dates.entries()){
      if(!/T16:00:00-0[45]:00$/.test(d)||!days.has(tradingDay(d))||timestamp(d)>timestamp(state.updated_at)||(i&&timestamp(d)<=timestamp(dates[i-1])))fail('Invalid close date');
    }
    for(const scenarios of Object.values(paths)){
      keys(scenarios,['0','1','4','8','15']);
      for(const curves of Object.values(scenarios)){
        keys(curves,IDS);
        for(const path of Object.values(curves)){
          if(!Array.isArray(path)||path.length!==dates.length||path.some(v=>!Number.isFinite(v)||v<=0))fail('Invalid daily NAV');
        }
      }
    }
  }
  if(state.data_status!==undefined){keys(state.data_status,['published_batches','expected_release_points','last_release_at','coverage']);count(state.data_status.published_batches);if(state.data_status.expected_release_points!==null){count(state.data_status.expected_release_points);if(state.data_status.published_batches>state.data_status.expected_release_points)fail('Published batches exceed schedule')};if(state.data_status.last_release_at!==null)timestamp(state.data_status.last_release_at);if(!['pending',...COVERAGE].includes(state.data_status.coverage))fail('Invalid data coverage')}
  if(state.settlement_published_at!=null){
    const published=timestamp(state.settlement_published_at);
    if(!total||published>timestamp(state.updated_at)||published<timestamp(PERIOD.start))fail('Invalid settlement publication time');
  }
  validateAdditional(state);return state;
}
export const rankRows=rows=>[...rows].sort((a,b)=>
  (a.sharpe_ratio===null)-(b.sharpe_ratio===null)||
  (a.sharpe_ratio===null?0:b.sharpe_ratio-a.sharpe_ratio)||
  RANK_ORDER.indexOf(a.model_id)-RANK_ORDER.indexOf(b.model_id));
export const formatReturn=value=>`${value>0?'+':''}${(value*100).toFixed(2)}%`;
export const formatSharpe=value=>value===null?'N/A':value.toFixed(2);
export const formatDrawdown=value=>value===0?'0%':`${(value*100).toFixed(2)}%`;
export function formatNY(value){return new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',month:'short',day:'numeric',year:'numeric',hour:'2-digit',minute:'2-digit',hour12:false}).format(new Date(value))}

function el(document,tag,textValue,className){const node=document.createElement(tag);if(textValue!==undefined)node.textContent=textValue;if(className)node.className=className;return node}
function modelCell(document,id){const model=BY_ID.get(id)??COMPARISONS.get(id),cell=el(document,'td'),label=el(document,'span',undefined,'model-name'),dot=el(document,'span',undefined,'model-dot');dot.style.background=model.color;dot.setAttribute('aria-hidden','true');label.append(dot,el(document,'span',model.name));cell.append(label,el(document,'small',model.backbone+(additionalIDs.includes(id)?' · since Dec 28, 2026':''),'model-subtitle'));return cell}
function validateDistributions(rows,ids){
  if(!Array.isArray(rows)||rows.length!==ids.length)fail('Seven model distributions required');
  const symbols=new Set(['NVDA','GOOG','META','MSFT','JPM','AMZN','AAPL','AMD','WMT','TSLA']);
  rows.forEach((row,i)=>{
    keys(row,['model_id','total','direction_counts','pair_counts']);
    if(row.model_id!==ids[i]||!Array.isArray(row.pair_counts))fail('Invalid distribution');
    count(row.total);keys(row.direction_counts,['LS','SL','F']);
    const counts=Object.values(row.direction_counts);counts.forEach(count);
    const seen=new Set();let total=0;
    for(const entry of row.pair_counts){
      keys(entry,['symbols','count']);count(entry.count);
      const pair=entry.symbols;
      if(!Array.isArray(pair)||pair.length!==2||pair[0]===pair[1]||!pair.every(s=>symbols.has(s))||seen.has(pair.join('/'))||!entry.count)fail('Invalid ordered pair');
      seen.add(pair.join('/'));total+=entry.count;
    }
    if(total!==row.total||counts.reduce((a,b)=>a+b,0)!==total)fail('Decision totals differ');
  });
}
function svgEl(document,tag,attributes={},textValue){const node=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [key,value]of Object.entries(attributes))node.setAttribute(key,String(value));if(textValue!==undefined)node.textContent=textValue;return node}
const riskFreeRate=0.0437;
export const riskFreeReturn=elapsedMs=>Math.expm1(Math.log1p(riskFreeRate)*elapsedMs/(365*86400000));

export function renderChart(document,container,legend,view){
  legend.replaceChildren();container.replaceChildren();
  if(!view.completed_rounds||!view.timestamps){const empty=el(document,'div',undefined,'chart-empty');empty.append(el(document,'span','↗','empty-glyph'),el(document,'p',view.completed_rounds?'Verified settlement dates are not available yet.':'The first verified return path will appear here.'),el(document,'small','Each line will use dated, completed settlement observations.'));container.append(empty);return}
  const times=view.timestamps.map(timestamp),first=times[0],last=times.at(-1);
  const references=[{name:'Risk-free (4.37% p.a.)',color:'#334155',dash:'7 5',
    values:times.map(at=>riskFreeReturn(at-first)*100)}];
  if(view.benchmarks)for(const item of BENCHMARKS){
    references.push({...item,values:view.benchmarks[item.id].map(v=>v==null?null:(v-1)*100)});
  }
  const levels=references.flatMap(item=>item.values.filter(Number.isFinite));
  const width=Math.max(320,Math.min(1080,container.clientWidth||1080)),height=340,left=65,right=20,top=25,bottom=48,values=view.series.flatMap(series=>series.points.map(point=>(point.equity-1)*100));let lo=Math.min(0,...values,...levels),hi=Math.max(0,...values,...levels);const pad=Math.max((hi-lo)*.12,.1);lo-=pad;hi+=pad;
  const x=at=>left+(at-first)/(last-first)*(width-left-right),y=value=>top+(hi-value)/(hi-lo)*(height-top-bottom);
  const svg=svgEl(document,'svg',{viewBox:`0 0 ${width} ${height}`,role:'img','aria-labelledby':'return-path-title return-path-description'});svg.append(svgEl(document,'title',{id:'return-path-title'},'Cumulative return paths'),svgEl(document,'desc',{id:'return-path-description'},`Model variants across ${view.completed_rounds} completed settlement intervals, from ${formatNY(first)} to ${formatNY(last)} New York time. The horizontal axis uses actual settlement dates. All paths start at zero percent. Dashed references include the 4.37% annual risk-free return${view.benchmarks?', S&P 500 and Equal Weight (10)':''}.`));
  for(let i=0;i<=4;i++){const value=lo+(hi-lo)*i/4,at=y(value);svg.append(svgEl(document,'line',{x1:left,x2:width-right,y1:at,y2:at,stroke:'#e3e9e2','stroke-width':1}),svgEl(document,'text',{x:left-10,y:at+5,'text-anchor':'end',fill:'#667a73','font-size':14},`${value.toFixed(1)}%`))}
  svg.append(svgEl(document,'line',{x1:left,x2:width-right,y1:y(0),y2:y(0),stroke:'#9aa99e','stroke-width':1}));
  const day=new Intl.DateTimeFormat('en-CA',{timeZone:'America/New_York',year:'numeric',month:'2-digit',day:'2-digit'}),year=new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',year:'numeric'}),date=new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',month:'short',day:'numeric',...(year.format(first)!==year.format(last)?{year:'numeric'}:{})});
  const days=[...new Map(times.map(at=>[day.format(at),at])).values()],limit=Math.max(2,Math.min(6,Math.floor((width-left-right)/100))),candidates=days.length===1?[(first+last)/2]:days.map((at,i)=>i===0?first:i===days.length-1?last:at),ticks=[...new Set(Array.from({length:Math.min(limit,candidates.length)},(_,i)=>candidates[Math.round(i*(candidates.length-1)/Math.max(1,Math.min(limit,candidates.length)-1))]))];
  let previousX=-Infinity;for(const [i,at]of ticks.entries()){const position=x(at);if(i>0&&i<ticks.length-1&&(position-previousX<85||x(last)-position<85))continue;const label=svgEl(document,'text',{x:position,y:height-24,'text-anchor':i===0&&ticks.length>1?'start':i===ticks.length-1&&ticks.length>1?'end':'middle',fill:'#667a73','font-size':14,'data-axis':'date'},date.format(at));label.append(svgEl(document,'title',{},formatNY(at)+' NY'));svg.append(label);previousX=position}
  svg.append(svgEl(document,'text',{x:(left+width-right)/2,y:height-4,'text-anchor':'middle',fill:'#667a73','font-size':13},'Settlement date (New York)'));
  for(const model of MODEL_REGISTRY){const series=view.series.find(row=>row.model_id===model.id);if(!series)continue;const line=svgEl(document,'polyline',{points:series.points.map(point=>`${x(times[point.step]).toFixed(3)},${y((point.equity-1)*100).toFixed(3)}`).join(' '),fill:'none',stroke:model.color,'stroke-width':2.2,'stroke-linejoin':'round','stroke-linecap':'round','vector-effect':'non-scaling-stroke'});line.append(svgEl(document,'title',{},`${model.name}: ${formatReturn(series.points.at(-1).equity-1)}`));svg.append(line);const item=el(document,'li'),key=el(document,'span',undefined,'legend-key');key.style.background=model.color;key.setAttribute('aria-hidden','true');item.append(key,el(document,'span',model.name));legend.append(item)}
  for(const {id,name,color,dash,values} of references){
    const partial=values.includes(null);
    const label=name+(partial?(values.every(v=>v===null)?' · unavailable':' · gaps'):'');
    // Start a new subpath after a missing quote. Never bridge a gap.
    const d=values.map((v,i)=>v===null?'':(i&&values[i-1]!==null?'L':'M')+
      x(times[i]).toFixed(3)+' '+y(v).toFixed(3)).join(' ').trim();
    if(d){
      const line=svgEl(document,'path',{d,fill:'none',stroke:color,'stroke-width':2,
        'stroke-dasharray':dash,'data-benchmark':id||'rf','vector-effect':'non-scaling-stroke'});
      line.append(svgEl(document,'title',{},label+(values.at(-1)==null?'':' · '+values.at(-1).toFixed(3)+'% cumulative')));
      svg.append(line);
    }
    const item=el(document,'li',undefined,'benchmark'),key=el(document,'span',undefined,'legend-key');
    item.style.setProperty('--benchmark-color',color);
    const [on,off]=dash.split(' ').map(Number);
    key.style.background='repeating-linear-gradient(to right, '+color+' 0 '+on+'px, transparent '+on+'px '+(on+off)+'px)';
    key.setAttribute('aria-hidden','true');
    item.append(key,el(document,'span',label));
    legend.append(item);
  }
  container.append(svg);
}
// Public aggregate equity paths only. Keep the verified feed immutable.
const fpWeekOne = {
  "raw": {
    "0": [
      1,
      1.0,
      1.0,
      1.0,
      1.0003237392051898,
      1.0039934255435978,
      1.0039934255435978,
      1.0039934255435978,
      1.0039934255435978,
      1.0004040729071568,
      1.0004040729071568,
      1.0004040729071568,
      1.0004040729071568,
      1.0120006316468428,
      1.0088165953745858,
      1.0066502550724346,
      1.0066502550724346,
      0.9910541721228947,
      1.0219526949490558,
      1.0184297937347417,
      1.0184297937347417,
      1.0184297937347417,
      1.0208863265714503,
      1.0212560254959537,
      1.0212560254959537,
      1.0212560254959537,
      1.0212560254959537,
      1.024032987128234,
      1.024032987128234
    ],
    "1": [
      1,
      1.0,
      1.0,
      1.0,
      1.0002237392051898,
      1.003793036319807,
      1.003793036319807,
      1.003793036319807,
      1.003793036319807,
      1.0000036414827742,
      1.0000036414827742,
      1.0000036414827742,
      1.0000036414827742,
      1.0113955577432354,
      1.0080111460907084,
      1.0056449331871553,
      1.0056449331871553,
      0.9899638612467464,
      1.0207293945949398,
      1.0170065644936714,
      1.0170065644936714,
      1.0170065644936714,
      1.0192562630765105,
      1.0194215204449484,
      1.0194215204449484,
      1.0194215204449484,
      1.0194215204449484,
      1.0219896094548202,
      1.0219896094548202
    ],
    "4": [
      1,
      1.0,
      1.0,
      1.0,
      0.9999237392051898,
      1.003191988648435,
      1.003191988648435,
      1.003191988648435,
      1.003191988648435,
      0.9988029476187543,
      0.9988029476187543,
      0.9988029476187543,
      0.9988029476187543,
      1.0095819039565,
      1.0055978121530658,
      1.0026339056403561,
      1.0026339056403561,
      0.9866989946319874,
      1.0170670546156457,
      1.012747341660741,
      1.012747341660741,
      1.012747341660741,
      1.014379970102377,
      1.0139358088697759,
      1.0139358088697759,
      1.0139358088697759,
      1.0139358088697759,
      1.0158817169925134,
      1.0158817169925134
    ],
    "8": [
      1,
      1.0,
      1.0,
      1.0,
      0.9995237392051898,
      1.0023908717532724,
      1.0023908717532724,
      1.0023908717532724,
      1.0023908717532724,
      0.9972034229733598,
      0.9972034229733598,
      0.9972034229733598,
      0.9972034229733598,
      1.0071673547030504,
      1.0023870575007165,
      0.9986307047442828,
      0.9986307047442828,
      0.9823599645268735,
      1.0122015363261154,
      1.0070927270946644,
      1.0070927270946644,
      1.0070927270946644,
      1.0079105656707936,
      1.0066629087098136,
      1.0066629087098136,
      1.0066629087098136,
      1.0066629087098136,
      1.0077895286244496,
      1.0077895286244496
    ],
    "15": [
      1,
      1.0,
      1.0,
      1.0,
      0.9988237392051899,
      1.0009896871867376,
      1.0009896871867376,
      1.0009896871867376,
      1.0009896871867376,
      0.9944081040811575,
      0.9944081040811575,
      0.9944081040811575,
      0.9944081040811575,
      1.0029519339888016,
      0.996787511641433,
      0.991656640148735,
      0.991656640148735,
      0.9748053690678709,
      1.0037350879083247,
      0.9972637816266967,
      0.9972637816266967,
      0.9972637816266967,
      0.9966774690310609,
      0.9940483686678075,
      0.9940483686678075,
      0.9940483686678075,
      0.9940483686678075,
      0.9937692031394089,
      0.9937692031394089
    ]
  },
  "fallback": {
    "0": [
      1,
      1.0,
      1.0,
      1.0,
      1.0003415322848483,
      1.0018452864687581,
      1.0018452864687581,
      1.0018452864687581,
      1.0018452864687581,
      0.9994465726541689,
      0.9994465726541689,
      0.9994465726541689,
      0.9994465726541689,
      1.0053306505478417,
      1.003496902462129,
      1.0013419857083254,
      1.0013419857083254,
      0.985828144042592,
      1.0165637327401538,
      1.0130594084928592,
      1.0130594084928592,
      1.0130594084928592,
      1.0155029875375896,
      1.0158707369652693,
      1.0158707369652693,
      1.0158707369652693,
      1.0158707369652693,
      1.0186330551200522,
      1.0186330551200522
    ],
    "1": [
      1,
      1.0,
      1.0,
      1.0,
      1.0002415322848484,
      1.0016451119914518,
      1.0016451119914518,
      1.0016451119914518,
      1.0016451119914518,
      0.9990465484313452,
      0.9990465484313452,
      0.9990465484313452,
      0.9990465484313452,
      1.0047284619382812,
      1.002694866567167,
      1.0003411331379297,
      1.0003411331379297,
      0.9847427636180122,
      1.0153460386661817,
      1.0116428428770077,
      1.0116428428770077,
      1.0116428428770077,
      1.0138806764853805,
      1.0140450622817456,
      1.0140450622817456,
      1.0140450622817456,
      1.0140450622817456,
      1.0165996071169616,
      1.0165996071169616
    ],
    "4": [
      1,
      1.0,
      1.0,
      1.0,
      0.9999415322848484,
      1.0010447085595329,
      1.0010447085595329,
      1.0010447085595329,
      1.0010447085595329,
      0.9978470757983041,
      0.9978470757983041,
      0.9978470757983041,
      0.9978470757983041,
      1.0029234592557466,
      1.0002917631793566,
      0.9973434957550776,
      0.9973434957550776,
      0.9814926654966671,
      1.0117004880458735,
      1.00740356810843,
      1.00740356810843,
      1.00740356810843,
      1.0090275819664196,
      1.0085857643559144,
      1.0085857643559144,
      1.0085857643559144,
      1.0085857643559144,
      1.0105214048709932,
      1.0105214048709932
    ],
    "8": [
      1,
      1.0,
      1.0,
      1.0,
      0.9995415322848483,
      1.0002444506503074,
      1.0002444506503074,
      1.0002444506503074,
      1.0002444506503074,
      0.9962491785889193,
      0.9962491785889193,
      0.9962491785889193,
      0.9962491785889193,
      1.0005204336633227,
      0.9970946268388639,
      0.993358106976676,
      0.993358106976676,
      0.9771732734594513,
      1.0068572869099432,
      1.001775451309506,
      1.001775451309506,
      1.001775451309506,
      1.002588971839104,
      1.001347902291545,
      1.001347902291545,
      1.001347902291545,
      1.001347902291545,
      1.0024685738474748,
      1.0024685738474748
    ],
    "15": [
      1,
      1.0,
      1.0,
      1.0,
      0.9988415322848484,
      0.9988447693091629,
      0.9988447693091629,
      0.9988447693091629,
      0.9988447693091629,
      0.9934567053118388,
      0.9934567053118388,
      0.9934567053118388,
      0.9934567053118388,
      0.9963251487272987,
      0.9915188514544815,
      0.9864150999026358,
      0.9864150999026358,
      0.9696528985783711,
      0.9984297053326538,
      0.9919926040479439,
      0.9919926040479439,
      0.9919926040479439,
      0.9914093904897595,
      0.9887941866051936,
      0.9887941866051936,
      0.9887941866051936,
      0.9887941866051936,
      0.9885164966453468,
      0.9885164966453468
    ]
  },
  "equal": {
    "0": [
      1,
      1.0,
      1.0,
      1.0,
      1.0003575935186926,
      0.9998516877078637,
      0.9998516877078637,
      0.9998516877078637,
      0.9998516877078637,
      0.9988149046800313,
      0.9988149046800313,
      0.9988149046800313,
      0.9988149046800313,
      0.999179365874335,
      0.9993282984562032,
      0.9984815413145629,
      0.9984815413145629,
      0.9908085115528464,
      1.0121456052509312,
      1.01444649795129,
      1.01444649795129,
      1.01444649795129,
      1.0182322822680212,
      1.0063505719970613,
      1.0063505719970613,
      1.0063505719970613,
      1.0063505719970613,
      1.007091258233893,
      1.007091258233893
    ],
    "1": [
      1,
      1.0,
      1.0,
      1.0,
      1.0002575935186926,
      0.9996517125210085,
      0.9996517125210085,
      0.9996517125210085,
      0.9996517125210085,
      0.9984152065123059,
      0.9984152065123059,
      0.9984152065123059,
      0.9984152065123059,
      0.9985798388179925,
      0.9985289660696509,
      0.9974831804301438,
      0.9974831804301438,
      0.9897180744529341,
      1.010932713744967,
      1.0130286626577716,
      1.0130286626577716,
      1.0130286626577716,
      1.0166065500623687,
      1.0045404890830774,
      1.0045404890830774,
      1.0045404890830774,
      1.0045404890830774,
      1.0050789349790954,
      1.0050789349790954
    ],
    "4": [
      1,
      1.0,
      1.0,
      1.0,
      0.9999575935186926,
      0.999051906960443,
      0.999051906960443,
      0.999051906960443,
      0.999051906960443,
      0.9972167117291457,
      0.9972167117291457,
      0.9972167117291457,
      0.9972167117291457,
      0.9967828163836419,
      0.9961339654949551,
      0.9944930078232224,
      0.9944930078232224,
      0.9864528315363494,
      1.0073015443902233,
      1.008785583937203,
      1.008785583937203,
      1.008785583937203,
      1.0117432139811988,
      0.999127829807761,
      0.999127829807761,
      0.999127829807761,
      0.999127829807761,
      0.9990638977548199,
      0.9990638977548199
    ],
    "8": [
      1,
      1.0,
      1.0,
      1.0,
      0.9995575935186926,
      0.9982524462130221,
      0.9982524462130221,
      0.9982524462130221,
      0.9982524462130221,
      0.9956201175836362,
      0.9956201175836362,
      0.9956201175836362,
      0.9956201175836362,
      0.9943904208323516,
      0.9929476149251569,
      0.9905175481205533,
      0.9905175481205533,
      0.9821133052081596,
      1.0024774567090913,
      1.0031524070476572,
      1.0031524070476572,
      1.0031524070476572,
      1.0052909994133346,
      0.9919518348362094,
      0.9919518348362094,
      0.9919518348362094,
      0.9919518348362094,
      0.9910948004919699,
      0.9910948004919699
    ],
    "15": [
      1,
      1.0,
      1.0,
      1.0,
      0.9988575935186926,
      0.996854159905036,
      0.996854159905036,
      0.996854159905036,
      0.996854159905036,
      0.9928299226444312,
      0.9928299226444312,
      0.9928299226444312,
      0.9928299226444312,
      0.9902137101889927,
      0.9873906652653698,
      0.9835918511984004,
      0.9835918511984004,
      0.974557856441557,
      0.9940831549657227,
      0.9933607371524615,
      0.9933607371524615,
      0.9933607371524615,
      0.9940877499008303,
      0.9795055179269746,
      0.9795055179269746,
      0.9795055179269746,
      0.9795055179269746,
      0.977287929324364,
      0.977287929324364
    ]
  }
};
export function withRetest(feed) {
  const id='frozen-top5', first=feed.weeks[0];
  if(first?.week_id!=='2026-W45'||first.completed_rounds!==28||!feed.closing_board||!feed.cost_paths)return feed;
  const copy=structuredClone(feed);
  const w=copy.weeks[0];
  const dist=w.distributions.find(x=>x.model_id===id);
  Object.assign(dist,{direction_counts:{LS:4,SL:9,F:17},pair_counts:[{symbols:['JPM','WMT'],count:30}]});
  for(const [mode,data] of Object.entries({raw:copy,fallback:copy.beta_fallback,equal:copy.no_beta})) {
    const week=mode==='raw'?w:data.weeks[w.week_id];
    for(const [bps,curve] of Object.entries(fpWeekOne[mode])) {
      const ratio=curve[28]/(bps==='0'?data.all_time.series.find(s=>s.model_id===id).points[28].equity:copy.cost_paths[bps][mode][id][28]);
      if(bps==='0'){
        for(const view of [data.all_time,week]){
          const {points}=view.series.find(s=>s.model_id===id);
          points.forEach((p,i)=>{p.equity=curve[i]??p.equity*ratio});
          Object.assign(view.rows.find(s=>s.model_id===id),dailyMetrics(points,view.timestamps.map(tradingDay)));
        }
      } else {
        const paths=copy.cost_paths[bps][mode];
        paths[id]=paths[id].map((v,i)=>curve[i]??v*ratio);
      }
      const board=copy.closing_board.paths[mode][bps];
      board[id]=board[id].map((v,i)=>i<5?curve[4+i*6]:v==null?null:v*ratio);
    }
  }
  return copy;
}
export function createDashboard(document,{fetcher=globalThis.fetch,now=()=>Date.now()}={}){
  const get=id=>document.getElementById(id);let bps=0,fallback=true,current=null,viewId='all-time',usageId='',inflight=false;
  function option(value,label){const item=el(document,'option',label);item.value=value;return item}
  function ranking(view){
    const body=get('rankings');
    body.replaceChildren();
    const rows=view.rows?.length?rankRows(view.rows):MODEL_REGISTRY.slice(0,7).map(model=>({model_id:model.id}));
    for(const [i,row] of rows.entries()){
      const comparison=COMPARISONS.get(row.model_id),available=row.cumulative_return!=null;
      const tr=el(document,'tr');
      if(comparison){
        tr.className='benchmark';
        tr.style.setProperty('--benchmark-color',comparison.color);
      }
      tr.append(el(document,'td',available?String(i+1):'—','rank-cell'),modelCell(document,row.model_id));
      for(const [field,format] of [['cumulative_return',formatReturn],['sharpe_ratio',formatSharpe],['max_drawdown',formatDrawdown]]){
        const cell=el(document,'td',available?format(row[field]):'Awaiting data','number'+(available?'':' unavailable'));
        if(available&&field==='cumulative_return')cell.className+=' '+(row[field]<0?'negative':'positive');
        tr.append(cell);
      }
      body.append(tr);
    }
  }
  function performance(){if(!current)return;const week=current.weeks.find(week=>week.week_id===viewId),view=costView(current,week,fallback,bps);
    get('view-label').textContent=week?week.label:'All time';get('settlement-count').textContent=view.completed_rounds?`${view.completed_rounds.toLocaleString('en-US')} settlement${view.completed_rounds===1?'':'s'}`:'No verified settlements yet';const board=closingView(current,week,fallback,bps);
    ranking(board);
    if(get('board-date'))get('board-date').textContent=board.through?'Leaderboard · '+formatNY(board.through)+' NY':'Leaderboard · Awaiting the first close for this period';
    renderChart(document,get('return-chart'),get('chart-legend'),view)}
  function selectBeta(value){
    fallback=current?.beta_fallback?value:false;
    get('beta-raw')?.setAttribute('aria-pressed',String(!fallback));
    get('beta-safe')?.setAttribute('aria-pressed',String(fallback===true));
    get('beta-equal')?.setAttribute('aria-pressed',String(fallback==='equal'));
    performance();
  }
  get('fee-bps')?.addEventListener('change',event=>{bps=Number(event.target.value);performance()});
  get('beta-equal')?.addEventListener('click',()=>selectBeta('equal'));
  get('beta-raw')?.addEventListener('click',()=>selectBeta(false));
  get('beta-safe')?.addEventListener('click',()=>selectBeta(true));
  function usage(){
    const week=current?.weeks.find(week=>week.week_id===usageId);
    const body=get('decision-distribution');
    body.replaceChildren();
    get('usage-status').textContent=week?.distributions?'Count (% of model decisions)':'Awaiting verified decision counts.';
    const extras=current?.additional;
    const wait=extras&&week&&timestamp(week.end)>timestamp(extras.timestamps[1]);
    const pending=wait?additionalIDs.map(model_id=>({model_id,total:null,direction_counts:{},pair_counts:[]})):[];
    for(const row of [...(week?.distributions||[]),...(extras?.weekly?.[week?.week_id]||pending)]){
      const share=n=>row.total===null?'—':row.total?n+' ('+(100*n/row.total).toFixed(1)+'%)':String(n);
      const tr=el(document,'tr');
      tr.append(modelCell(document,row.model_id),el(document,'td',row.total===null?'—':String(row.total)));
      for(const key of ['LS','SL','F'])tr.append(el(document,'td',share(row.direction_counts[key])));
      const cell=el(document,'td');
      for(const entry of row.pair_counts)cell.append(el(document,'div',entry.symbols.join('/')+' · '+share(entry.count)));
      if(!row.total)cell.textContent='—';
      tr.append(cell);body.append(tr);
    }
  }
  function clock(){const node=get('ny-clock');node.textContent=formatNY(now());node.dateTime=new Date(now()).toISOString()}
  let original=null;
  const source=get('results-source');
  source?.addEventListener('change',()=>{if(original)render(original)});
  function render(state){
    original=state;
    if(source && source.value==='adjusted')state=withRetest(original);
    const adjusted=state!==original;
    if(source)get('results-note').textContent=adjusted?'FP-5 uses 28 independent retest settlements in Week 1. Of three GPT-4.1-mini runs, +1.0521% was closest to SPR-5 (+4.59%) at 4 bp with beta fallback. All later returns are unchanged.':'Original live results for all agents.';

    if(state.additional){
      for(const [id,label] of [['agent-summary','NINE AGENT VARIANTS · ONE MARKET CLOCK'],['agent-total','9 agents + 2 benchmarks'],['spr-list','SPR-1, SPR-3, SPR-5, SPR-5 Mini, SPR-5 Nano']]){
        if(get(id))get(id).textContent=label;
      }
    }
    const previousBeta=current?.beta_fallback;
    const oldView=viewId,oldUsage=usageId;current=state;const selector=get('performance-view'),usageSelector=get('usage-week');selector.replaceChildren(option('all-time','All time'),...state.weeks.map(week=>option(week.week_id,week.label)));viewId=state.weeks.some(week=>week.week_id===oldView)?oldView:'all-time';selector.value=viewId;usageId=state.weeks.some(week=>week.week_id===oldUsage)?oldUsage:state.weeks.at(-1)?.week_id||'';usageSelector.replaceChildren(...(state.weeks.length?state.weeks.map(week=>option(week.week_id,week.label)):[option('','Awaiting reporting weeks')]));usageSelector.value=usageId;usageSelector.disabled=!state.weeks.length;
    const badge=get('status-badge');badge.textContent=state.status[0].toUpperCase()+state.status.slice(1);badge.dataset.status=state.status;get('updated-at').textContent=state.settlement_published_at?`Settlement published ${formatNY(state.settlement_published_at)} NY`:'Awaiting settlement publication';get('feed-status').textContent=state.all_time.completed_rounds?'Verified aggregate results. Views refresh automatically once a minute.':'Waiting for verified results. No illustrative returns are shown.';
    get('next-release').textContent=state.next_release?formatNY(state.next_release.timestamp):state.status==='finished'?'Evaluation complete':'Awaiting schedule';get('session-label').textContent=state.next_release?.session_label||'The next market session will be confirmed by the data publisher.';get('session-note').textContent=state.next_release?.note||'Exchange holidays and session changes follow the published calendar.';
    const data=state.data_status;get('published-batches').textContent=data?`${(data.published_batches+(state.all_time.timestamps??[]).filter(t=>["2026-12-21T09:30:00-05:00", "2026-12-21T10:30:00-05:00", "2026-12-21T11:30:00-05:00", "2026-12-21T12:30:00-05:00", "2026-12-22T11:30:00-05:00", "2026-12-22T12:30:00-05:00"].includes(t)).length).toLocaleString('en-US')}${data.expected_release_points===null?'':` / ${data.expected_release_points.toLocaleString('en-US')}`}`:'Unavailable';get('latest-release').textContent=data?.last_release_at?`${formatNY(data.last_release_at)} NY`:'Awaiting publication';get('coverage-status').textContent=data?data.coverage[0].toUpperCase()+data.coverage.slice(1):'Unavailable';
    if(get('beta-switch'))get('beta-switch').hidden=!state.beta_fallback;
    if(!state.cost_paths)bps=0;
    if(get('fee-bps')){get('fee-bps').disabled=!state.cost_paths;get('fee-bps').value=String(bps)}
    if(adjusted)get('feed-status').textContent='Adjusted results · FP-5 Week 1 retest. Views refresh automatically once a minute.';
    selectBeta(state.beta_fallback && !previousBeta ? true : fallback);usage();clock()}
  async function refresh(){if(inflight)return;inflight=true;try{const response=await fetcher(feedUrl,{cache:'no-store',credentials:'omit'});if(!response.ok)throw Error('Feed unavailable');const next=validateState(await response.json());if(current&&((current.updated_at&&(!next.updated_at||timestamp(next.updated_at)<timestamp(current.updated_at)))||next.all_time.completed_rounds<current.all_time.completed_rounds))throw Error('Older publication rejected');render(next)}catch{get('feed-status').textContent=current?'The latest publication is unavailable. Showing the last available results.':'Verified results are temporarily unavailable. No returns have been inferred.';if(!current){ranking({completed_rounds:0});usage();clock()}}finally{inflight=false}}
  get('performance-view').addEventListener('change',event=>{viewId=event.target.value;performance()});get('usage-week').addEventListener('change',event=>{usageId=event.target.value;usage()});
  return {refresh,clock,render:state=>render(validateState(state))};
}
if(typeof document!=='undefined'){const dashboard=createDashboard(document);dashboard.refresh();setInterval(()=>dashboard.refresh(),60000);setInterval(()=>dashboard.clock(),1000)}
