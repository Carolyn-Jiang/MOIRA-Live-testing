import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {closingView,costView,riskFreeReturn,MODEL_REGISTRY,PERIOD,feedUrl,validateState,validateView,metrics,rankRows,formatReturn,formatSharpe,formatDrawdown,formatNY,renderChart,createDashboard} from '../docs/app.js';

const initial=()=>({schema:'moira.live-testing.website/1',status:'pending',timezone:'America/New_York',updated_at:null,
  period:structuredClone(PERIOD),next_release:null,all_time:{completed_rounds:0,rows:[],series:[]},
  weeks:[{week_id:'2026-W45',label:'2–6 November 2026',start:'2026-11-02T00:00:00-05:00',end:'2026-11-09T00:00:00-05:00',
    completed_rounds:0,rows:[],series:[],distributions:MODEL_REGISTRY.map(model=>({model_id:model.id,total:0,direction_counts:{LS:0,SL:0,F:0},pair_counts:[]}))}],
  data_status:{published_batches:0,expected_release_points:null,last_release_at:null,coverage:'unavailable'}});
function verified(){const state=initial();state.status='live';state.updated_at='2026-11-02T12:31:00-05:00';state.next_release={timestamp:'2026-11-02T12:30:00-05:00',session_label:'NYSE regular session',note:'Next scheduled data publication. Exchange holidays follow the verified calendar.'};const series=MODEL_REGISTRY.map((model,i)=>({model_id:model.id,points:[{step:0,equity:1},{step:1,equity:1+(i-2)/100},{step:2,equity:1+(i-1)/100}]}));const view={completed_rounds:2,rows:series.map(row=>({model_id:row.model_id,...metrics(row.points)})),series,timestamps:['2026-11-02T10:30:00-05:00','2026-11-02T11:30:00-05:00','2026-11-02T12:30:00-05:00']};state.all_time=structuredClone(view);Object.assign(state.weeks[0],structuredClone(view));state.data_status={published_batches:3,expected_release_points:850,last_release_at:'2026-11-02T11:30:00-05:00',coverage:'partial'};return state}
function fakeDocument(){const nodes=new Map();function element(tagName='div'){return {tagName,children:[],style:{setProperty(name,value){this[name]=value}},dataset:{},attributes:{},events:{},textContent:'',append(...children){this.children.push(...children)},replaceChildren(...children){this.children=[...children]},setAttribute(key,value){this.attributes[key]=value},addEventListener(event,handler){this.events[event]=handler}}}for(const id of ['fee-bps','beta-switch','beta-raw','beta-safe','beta-equal','decision-distribution','status-badge','next-release','session-label','session-note','ny-clock','performance-view','view-label','settlement-count','updated-at','feed-status','return-chart','chart-legend','rankings','usage-week','usage-status','published-batches','latest-release','coverage-status'])nodes.set(id,element());return {nodes,document:{getElementById:id=>nodes.get(id)||null,createElement:element,createElementNS:(_ns,tag)=>element(tag)}}}

test('initial feed is an honest pending six-model roster without invented performance or usage',()=>{const state=initial();assert.equal(validateState(state),state);assert.equal(state.status,'pending');assert.deepEqual(state.all_time,{completed_rounds:0,rows:[],series:[]});assert.ok(state.weeks[0].distributions.every(row=>row.total===0));assert.equal(MODEL_REGISTRY.length,6);assert.deepEqual(MODEL_REGISTRY.map(model=>model.id),['codex','finmem','moira','moira2-top1','moira2-top3','moira2-top5']);assert.equal(MODEL_REGISTRY[0].backbone,'gpt-6.1-sol');assert.ok(MODEL_REGISTRY.slice(1).every(model=>model.backbone==='gpt-4.1-mini'))});

test('the current published aggregate feed remains valid as actual data and usage advance',()=>{const state=JSON.parse(readFileSync(new URL('../docs/state.json',import.meta.url),'utf8'));assert.equal(validateState(state),state)});

test('fixed evaluation boundaries and NY daylight saving time match the requested dates',()=>{assert.equal(PERIOD.start,'2026-11-02T09:30:00-05:00');assert.equal(PERIOD.last_release,'2027-05-21T15:30:00-04:00');assert.equal(PERIOD.final_settlement,'2027-05-24T10:30:00-04:00');assert.match(formatNY(PERIOD.start),/09:30/);assert.match(formatNY(PERIOD.final_settlement),/10:30/);const state=initial();state.period.final_settlement='2027-05-24T09:30:00-04:00';assert.throws(()=>validateState(state))});

test('public schema rejects private fields, incorrect models and any fake initial flat result',()=>{for(const edit of [s=>s.api_key='secret',s=>s.all_time.actions=[],s=>s.weeks[0].distributions[0].prompt='private',s=>s.next_release={timestamp:PERIOD.start,session_label:'Session',note:'Safe note',raw_news:[]},s=>s.data_status.price=100,s=>s.all_time.rows=[{model_id:'codex',cumulative_return:0,sharpe_ratio:null,max_drawdown:0}]]){const state=initial();edit(state);assert.throws(()=>validateState(state))}const good=verified();assert.doesNotThrow(()=>validateState(good));for(const edit of [s=>s.all_time.rows[0].stock1='NVDA',s=>s.all_time.series[0].points[0].action='LS',s=>s.all_time.rows[0].model_id='participant',s=>s.all_time.rows[0].max_drawdown=-.01,s=>s.all_time.rows[0].sharpe_ratio=Infinity,s=>s.all_time.rows.pop(),s=>s.all_time.series.pop()]){const state=structuredClone(good);edit(state);assert.throws(()=>validateState(state))}});

test('paths require initial equity one, consecutive verified steps and independently checked risk metrics',()=>{const state=verified();assert.doesNotThrow(()=>validateView(state.all_time));for(const edit of [v=>v.series[0].points[0].equity=1.5,v=>v.series[0].points[1].step=2,v=>v.series[0].points.pop(),v=>v.series[0].points[1].equity=0,v=>v.rows[0].cumulative_return+=.1,v=>v.rows[0].sharpe_ratio=999,v=>v.rows[0].max_drawdown=.8]){const view=structuredClone(state.all_time);edit(view);assert.throws(()=>validateView(view))}const zero=metrics([{step:0,equity:1},{step:1,equity:1}]);assert.deepEqual(zero,{cumulative_return:0,sharpe_ratio:null,max_drawdown:0});assert.equal(formatSharpe(zero.sharpe_ratio),'N/A');assert.equal(formatDrawdown(0),'0%');assert.equal(formatDrawdown(.025),'2.50%');assert.equal(formatReturn(.01),'+1.00%')});

test('weekly views are independent, rebase paths to one, and must cover total completed rounds',()=>{const state=verified();assert.doesNotThrow(()=>validateState(state));state.weeks[0].completed_rounds=1;assert.throws(()=>validateState(state));const shifted=verified();shifted.weeks[0].series[0].points[0].equity=1.1;assert.throws(()=>validateState(shifted));const duplicate=verified();duplicate.weeks.push(structuredClone(duplicate.weeks[0]));assert.throws(()=>validateState(duplicate));assert.deepEqual(rankRows(verified().all_time.rows).map(row=>row.model_id),['moira2-top1','moira2-top3','moira2-top5','moira','finmem','codex'])});

test('ranking uses full-precision Sharpe rather than return, with negative values before N/A and stable ties',()=>{
  const sharpes=[null,-.5,0,1.23442,1.23441,-.5],returns=[5,1,9,-.5,100,1000];
  const rows=MODEL_REGISTRY.map((model,i)=>({model_id:model.id,sharpe_ratio:sharpes[i],cumulative_return:returns[i]}));
  const before=structuredClone(rows);
  assert.deepEqual(rankRows(rows).map(row=>row.model_id),['moira2-top1','moira2-top3','moira','finmem','moira2-top5','codex']);
  assert.deepEqual(rows,before);
  assert.deepEqual(rankRows([...rows].reverse().map(row=>({...row,sharpe_ratio:null}))).map(row=>row.model_id),MODEL_REGISTRY.map(model=>model.id));
});

test('all-time and selected weekly tables each rank their own verified Sharpe values',()=>{
  const state=verified(),week=state.weeks[0],{nodes,document}=fakeDocument();
  week.series=week.series.map((row,i)=>({...row,points:structuredClone(state.all_time.series.at(-1-i).points)}));
  week.rows=week.series.map(row=>({model_id:row.model_id,...metrics(row.points)}));
  const before=structuredClone(state),dashboard=createDashboard(document);
  const firstModel=()=>nodes.get('rankings').children[0].children[1].children[0].children[1].textContent;
  dashboard.render(state);assert.equal(firstModel(),'Moira 2.0 · Top K = 1');
  nodes.get('performance-view').events.change({target:{value:'2026-W45'}});assert.equal(firstModel(),'Moira');
  assert.deepEqual(state,before);
});

test('constant positive returns use the same floating-point zero-volatility threshold as the scorer',()=>{const points=[1,1.01,1.0201,1.030301].map((equity,step)=>({step,equity}));assert.equal(metrics(points).sharpe_ratio,null);assert.equal(metrics(points).max_drawdown,0);const view={completed_rounds:3,rows:MODEL_REGISTRY.map(model=>({model_id:model.id,...metrics(points)})),series:MODEL_REGISTRY.map(model=>({model_id:model.id,points:structuredClone(points)}))};assert.doesNotThrow(()=>validateView(view))});

test('only settlement publication advances the displayed time',()=>{
  const {nodes,document}=fakeDocument(),dashboard=createDashboard(document);
  const state=verified();
  state.settlement_published_at=state.updated_at;
  dashboard.render(state);
  const label=()=>nodes.get('updated-at').textContent;
  assert.match(label(),/Nov 2, 2026, 12:31 NY/);
  const original=label();
  state.updated_at='2026-11-03T16:00:00-05:00';
  dashboard.render(state);
  assert.equal(label(),original);
  assert.equal(nodes.get('decision-distribution').children.length,6);
  state.settlement_published_at='2026-11-04T16:00:00-05:00';
  assert.throws(()=>validateState(state));
});

test('weekly controls, six model rows and safe SVG paths',()=>{
 const {nodes,document}=fakeDocument(),dashboard=createDashboard(document);
 dashboard.render(initial());
 assert.equal(nodes.get('rankings').children[0].children[2].textContent,'Awaiting data');
 dashboard.render(verified());
 const svg=nodes.get('return-chart').children[0];
 assert.equal(svg.attributes.role,'img');
 assert.equal(svg.children.filter(node=>node.tagName==='polyline').length,6);
 assert.equal(nodes.get('chart-legend').children.length,7);
 nodes.get('performance-view').events.change({target:{value:'2026-W45'}});
 dashboard.render(verified());
 assert.equal(nodes.get('performance-view').value,'2026-W45');
 assert.ok(!JSON.stringify(svg).includes('stock1'));
 assert.ok(!JSON.stringify(svg).includes('api_key'));
});

test('refresh only fetches the public same-origin feed without credentials and keeps last verified results on failure',async()=>{const {nodes,document}=fakeDocument();let state=verified(),fail=false;const calls=[];const dashboard=createDashboard(document,{fetcher:async(url,options)=>{calls.push([url,options]);if(fail)throw Error('unavailable');return {ok:true,json:async()=>state}}});await dashboard.refresh();const rendered=nodes.get('return-chart').children[0];assert.equal(calls[0][0],feedUrl);assert.equal(calls[0][1].credentials,'omit');assert.equal(calls[0][1].cache,'no-store');fail=true;await dashboard.refresh();assert.equal(nodes.get('return-chart').children[0],rendered);assert.match(nodes.get('feed-status').textContent,/last verified/);fail=false;state={...state,updated_at:'2026-11-02T11:00:00-05:00'};await dashboard.refresh();assert.equal(nodes.get('return-chart').children[0],rendered);assert.match(nodes.get('feed-status').textContent,/last verified/);state=initial();await dashboard.refresh();assert.equal(nodes.get('return-chart').children[0],rendered);assert.match(nodes.get('feed-status').textContent,/last verified/)});

test('an unavailable first feed remains an honest pending roster without fabricated paths',async()=>{const {nodes,document}=fakeDocument();const dashboard=createDashboard(document,{fetcher:async()=>{throw Error('offline')}});await dashboard.refresh();assert.equal(nodes.get('rankings').children.length,6);assert.match(nodes.get('feed-status').textContent,/No returns have been inferred/);assert.ok(nodes.get('rankings').children.every(row=>row.children[2].textContent==='Awaiting data'))});

test('static UI keeps model-only purpose, private dataset login link, accessible controls and responsive layout',()=>{const html=readFileSync(new URL('../docs/index.html',import.meta.url),'utf8'),css=readFileSync(new URL('../docs/style.css',import.meta.url),'utf8'),script=readFileSync(new URL('../docs/app.js',import.meta.url),'utf8');assert.match(html,/<title>MOIRA Live Testing<\/title>/);assert.match(html,/<h1 id="page-heading">MOIRA<br><span>Live Testing<\/span><\/h1>/);assert.match(html,/2 Nov 2026 · 09:30/);assert.match(html,/21 May 2027 · 15:30/);assert.match(html,/24 May 2027 · 10:30/);assert.match(html,/Final entry · 09:30/);assert.match(html,/https:\/\/huggingface\.co\/datasets\/CarolynJiang\/MOIRA-Live-testing/);assert.match(html,/sign-in and repository permission/);assert.match(html,/for="performance-view"/);assert.match(html,/for="usage-week"/);assert.match(html,/aria-live="polite"/);assert.ok(!/<form|type="password"|Submit a pair|workers\.dev|iframe/.test(html));assert.ok(!/innerHTML|localStorage|Authorization|Bearer/.test(script));assert.match(css,/@media\(max-width:720px\)/);assert.match(css,/overflow-x:auto/);assert.match(css,/:focus-visible/);assert.match(css,/\.sr-only/)});


test('dated paths require increasing actual dates shared by total and weekly views',()=>{
  assert.doesNotThrow(()=>validateState(verified()));
  for(const edit of [s=>s.all_time.timestamps.pop(),s=>s.all_time.timestamps[1]=s.all_time.timestamps[0],s=>s.all_time.timestamps[1]='2026-11-02',s=>s.all_time.timestamps[2]='2026-11-03T12:30:00-05:00',s=>s.weeks[0].timestamps[0]='2026-11-02T09:30:00-05:00',s=>delete s.weeks[0].timestamps]){const s=verified();edit(s);assert.throws(()=>validateState(s))}
  const old=verified();delete old.all_time.timestamps;delete old.weeks[0].timestamps;assert.doesNotThrow(()=>validateState(old));
  const {nodes,document}=fakeDocument();createDashboard(document).render(old);assert.equal(nodes.get('return-chart').children[0].tagName,'div');assert.match(JSON.stringify(nodes.get('return-chart')),/settlement dates are not available/);
});

test('calendar date axis preserves weekend time gaps and never labels settlement step numbers',()=>{
  const {nodes,document}=fakeDocument(),view=verified().all_time;
  view.timestamps=['2026-11-06T15:30:00-05:00','2026-11-09T09:30:00-05:00','2026-11-09T10:30:00-05:00'];
  const original=structuredClone(view);renderChart(document,nodes.get('return-chart'),nodes.get('chart-legend'),view);
  const svg=nodes.get('return-chart').children[0],labels=svg.children.filter(n=>n.attributes['data-axis']==='date');
  assert.deepEqual(labels.map(n=>n.textContent),['Nov 6','Nov 9']);assert.ok(svg.children.some(n=>n.textContent==='Settlement date (New York)'));
  const xs=svg.children.find(n=>n.tagName==='polyline').attributes.points.split(' ').map(p=>Number(p.split(',')[0]));
  assert.ok((xs[1]-xs[0])/(xs[2]-xs[1])>65);assert.deepEqual(view,original);
  view.timestamps=['2026-11-02T10:30:00-05:00','2026-11-02T11:30:00-05:00','2026-11-02T12:30:00-05:00'];
  renderChart(document,nodes.get('return-chart'),nodes.get('chart-legend'),view);
  assert.deepEqual(nodes.get('return-chart').children[0].children.filter(n=>n.attributes['data-axis']==='date').map(n=>n.textContent),['Nov 2']);
});

test('risk-free path compounds by elapsed time and resets for each view',()=>{
  assert.equal(riskFreeReturn(0),0);
  assert.ok(Math.abs(riskFreeReturn(365*86400000)-0.0437)<1e-12);
  const {nodes,document}=fakeDocument(),view=verified().all_time;
  view.timestamps=['2026-11-06T15:30:00-05:00','2026-11-09T09:30:00-05:00','2026-11-09T10:30:00-05:00'];
  renderChart(document,nodes.get('return-chart'),nodes.get('chart-legend'),view);
  const path=nodes.get('return-chart').children[0].children.find(n=>n.tagName==='path');
  assert.equal(path.attributes['stroke-dasharray'],'7 5');
  assert.ok(path.children[0].textContent.includes(((1.0437**(67/8760)-1)*100).toFixed(3)+'%'));
  assert.equal(nodes.get('chart-legend').children.length,7);
});

test('Beta switch keeps the selected period and updates rankings and paths together',()=>{
  const state=JSON.parse(readFileSync(new URL('../docs/state.json',import.meta.url)));
  const {nodes,document}=fakeDocument(),dashboard=createDashboard(document);
  const check=(view,safe)=>{
    assert.equal(nodes.get(safe?'beta-safe':'beta-raw').attributes['aria-pressed'],'true');
    const week=state.weeks.find(w=>w.week_id===nodes.get('performance-view').value);
    const ranked=rankRows(closingView(state,week,safe,0).rows);
    const trs=nodes.get('rankings').children;
    assert.deepEqual(trs.map(tr=>tr.children[2].textContent),ranked.map(row=>formatReturn(row.cumulative_return)));
    const chart=document.createElement('div');
    const selected=costView(state,week,safe,0);
    assert.deepEqual(selected.series,view.series);
    renderChart(document,chart,document.createElement('ul'),selected);
    const lines=node=>node.children[0].children.filter(n=>n.tagName==='polyline').map(n=>n.attributes.points);
    assert.deepEqual(lines(nodes.get('return-chart')),lines(chart));
  };
  dashboard.render(state);
  check(state.beta_fallback.all_time,true);
  nodes.get('beta-raw').events.click();
  check(state.all_time,false);
  nodes.get('beta-safe').events.click();
  check(state.beta_fallback.all_time,true);
  for(const week of state.weeks.filter(w=>w.completed_rounds)){
    nodes.get('performance-view').events.change({target:{value:week.week_id}});
    dashboard.render(state);
    check(state.beta_fallback.weeks[week.week_id],true);
    nodes.get('beta-raw').events.click();
    check(week,false);
    nodes.get('beta-safe').events.click();
  }
  state.beta_fallback.all_time.rows[0].cumulative_return+=1;
  assert.throws(()=>validateState(state));
});

test('one-way costs refresh both chart and annualized ranks across periods and Beta modes',()=>{
  const state=JSON.parse(readFileSync(new URL('../docs/state.json',import.meta.url)));
  const {nodes,document}=fakeDocument(),dashboard=createDashboard(document);
  dashboard.render(state);
  const selector=nodes.get('fee-bps');
  assert.equal(selector.value,'0');
  for(const safe of [false,true,'equal']){
    nodes.get(safe==='equal'?'beta-equal':safe?'beta-safe':'beta-raw').events.click();
    for(const week of [null,...state.weeks.filter(w=>w.completed_rounds)]){
      nodes.get('performance-view').events.change({target:{value:week?.week_id||'all-time'}});
      for(const fee of [0,1,4,8,15]){
        selector.events.change({target:{value:String(fee)}});
        const view=costView(state,week,safe,fee);
        const trs=nodes.get('rankings').children;
        assert.deepEqual(trs.map(row=>row.children[3].textContent),rankRows(closingView(state,week,safe,fee).rows).map(row=>formatSharpe(row.sharpe_ratio)));
        const chart=document.createElement('div');
        renderChart(document,chart,document.createElement('ul'),view);
        assert.deepEqual(nodes.get('return-chart').children[0].children.map(n=>n.attributes.points),chart.children[0].children.map(n=>n.attributes.points));
      }
    }
  }
  dashboard.render(state);
  assert.equal(selector.value,'15');
  state.cost_paths['4'].raw.codex[1]=-1;
  assert.throws(()=>validateState(state));
});
test('intraday curve changes leave all 15 closing boards frozen and daily drawdown uses closes',()=>{
  const state=JSON.parse(readFileSync(new URL('../docs/state.json',import.meta.url)));
  for(const safe of [true,false,'equal'])for(const fee of [0,1,4,8,15]){
    const board=closingView(state,null,safe,fee);
    const path=state.closing_board.paths[safe==='equal'?'equal':safe?'fallback':'raw'][fee].codex;
    const peakSeries=[1,...path].map(equity=>({equity}));
    assert.equal(board.rows.find(r=>r.model_id==='codex').max_drawdown,metrics(peakSeries).max_drawdown);
    const base=safe==='equal'?state.no_beta:safe?state.beta_fallback:state;
    if(fee)state.cost_paths[fee][safe==='equal'?'equal':safe?'fallback':'raw'].codex.push(1.2);
    else base.all_time.series[0].points.push({step:171,equity:1.2});
    assert.deepEqual(closingView(state,null,safe,fee),board);
  }
  assert.equal(closingView(state,{start:'2027-05-24T00:00:00-04:00',end:'2027-05-31T00:00:00-04:00'},true,4).rows.length,0);
});

test('two dashed market paths and their ranked closes are fee independent across all periods',()=>{
  const state=JSON.parse(readFileSync(new URL('../docs/state.json',import.meta.url)));
  const {document,nodes}=fakeDocument();
  createDashboard(document).render(state);
  const paths=nodes.get('return-chart').children[0].children.filter(n=>n.tagName==='path');
  assert.deepEqual(paths.map(n=>n.attributes['data-benchmark']),['rf','sp500','equal_weight']);
  assert.ok(paths.every(n=>n.attributes['stroke-dasharray']));
  assert.equal(nodes.get('chart-legend').children.length,9);
  const rows=nodes.get('rankings').children;
  assert.equal(rows.length,8);
  const colored=rows.filter(r=>r.className==='benchmark');
  assert.equal(colored.length,2);
  for(const row of colored){
    const [, ,cr,sharpe,mdd]=row.children;
    assert.equal(cr.className,cr.textContent==='Awaiting data'?'number unavailable':
      cr.textContent.startsWith('-')?'number negative':'number positive');
    assert.equal(sharpe.className,mdd.className);
    assert.equal(sharpe.className,cr.className==='number unavailable'?'number unavailable':'number');
  }
  const colors=new Set(colored.map(r=>r.style['--benchmark-color']));
  assert.equal(colors.size,2);
  assert.deepEqual(colors,new Set(paths.slice(1).map(n=>n.attributes.stroke)));
  for(const week of [null,...state.weeks.filter(w=>w.completed_rounds)]){
    const baseline=costView(state,week,true,0).benchmarks;
    const reference=closingView(state,week,true,0).rows.slice(6);
    for(const mode of [false,true,'equal'])for(const fee of [0,1,4,8,15]){
      const v=costView(state,week,mode,fee);
      assert.deepEqual(v.benchmarks,baseline);
      for(const [key,values] of Object.entries(v.benchmarks)){
        const start=state.all_time.timestamps.indexOf(v.timestamps[0]);
        const curve=state.benchmarks[key];
        if(curve[start]!=null)assert.equal(values[0],1);
        assert.equal(values.length,v.timestamps.length);
        if(curve[start]!=null&&curve[start+values.length-1]!=null)
          assert.equal(values.at(-1),curve[start+values.length-1]/curve[start]);
      }
      assert.deepEqual(closingView(state,week,mode,fee).rows.slice(6),reference);
    }
  }
});

test('benchmark Sharpe uses only daily RF, and live gaps never turn into flat returns',()=>{
  const s=JSON.parse(readFileSync(new URL('../docs/state.json',import.meta.url)));
  const daily=s.closing_board.benchmarks.equal_weight;
  daily.fill(1);daily[0]=1.1;
  const excess=daily.map((v,i)=>v/(i?daily[i-1]:1)-1-(1.0437**(1/252)-1));
  const avg=excess.reduce((x,y)=>x+y)/daily.length;
  const sd=Math.sqrt(excess.reduce((x,y)=>x+(y-avg)**2,0)/(daily.length-1));
  const board=()=>closingView(s,null,'equal',15).rows.find(r=>r.model_id==='equal_weight');
  assert.ok(Math.abs(board().sharpe_ratio-avg/sd*Math.sqrt(252))<1e-10);
  const prior=board();
  s.benchmarks.equal_weight[2]=null;
  const {nodes,document}=fakeDocument();
  createDashboard(document).render(s);
  const path=nodes.get('return-chart').children[0].children.find(n=>n.attributes['data-benchmark']==='equal_weight');
  assert.ok(path.attributes.d.split('M').length>=3);
  assert.deepEqual(board(),prior);
  daily[1]=null;
  assert.equal(board().sharpe_ratio,null);
  assert.equal(board().cumulative_return,null);
  s.benchmarks.sp500.pop();
  assert.throws(()=>validateState(s));
});
