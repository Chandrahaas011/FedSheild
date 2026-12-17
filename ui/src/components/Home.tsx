import { useState } from 'react'
import { ArrowRight, Play, ShieldCheck, Waveform } from '@phosphor-icons/react'

const labels = { selection_only: 'Selection only', nominated: 'Confirm one', screen_all: 'Screen all', pooled: 'Pooled' }
const states = { passed: 'Passed audit', failed: 'Failed audit', withheld: 'Withheld' }
export type Decision = {
  source: string; seed: string; mode: string; block: string
  state: keyof typeof states; policy: keyof typeof labels; action: string; budget: string
  fpr: string; upper: string
}

function Signal() {
  return <div className="signal" aria-hidden="true">
    <svg viewBox="0 0 440 260" fill="none">
      <defs><linearGradient id="trace"><stop stopColor="#a2aaff" stopOpacity="0"/><stop offset=".52" stopColor="#93e7ff"/><stop offset="1" stopColor="#a0aeff" stopOpacity="0"/></linearGradient></defs>
      {Array.from({length: 31}, (_, i) => {
        const y = 10 + i*8
        return <path key={i} d={`M0 ${y} C115 ${y},125 ${210-i*6},232 130 S330 ${y},440 ${y}`} stroke="url(#trace)" strokeWidth={i%5 ? .8 : 2}/>
      })}
      {[52,74,95].map(r=><circle key={r} cx="232" cy="130" r={r} stroke="#b9dcff" strokeOpacity=".4" strokeDasharray={r===74?'2 6':'none'}/>)}
      <circle cx="232" cy="130" r="50" fill="#20225b"/>
      <circle cx="232" cy="56" r="5" fill="#8df2de"/>
      <circle cx="327" cy="130" r="4" fill="white"/>
    </svg><ShieldCheck weight="duotone"/>
  </div>
}

export function Decisions({ rows }: { rows: Decision[] }) {
  const [source,setSource] = useState('nf_unsw_nb15_v2')
  const [block,setBlock] = useState('fresh')
  const [mode,setMode] = useState('Wilson')
  const [seed,setSeed] = useState('')
  const group = rows.filter(r=>r.source===source && r.mode===mode && r.block===block)
  const seeds = [...new Set(group.map(r=>r.seed))].sort()
  const current = seeds.includes(seed) ? seed : seeds.find(s=>group.some(r=>r.seed===s && r.state==='failed')) ?? seeds[0]
  return <section className="matrix panel">
    <div className="matrix-head"><div><h2>Clean-label resumptions</h2><p>Compare all four decisions on the same split.</p></div>
      <div className="filters">
        <label>Study<select value={block} onChange={e=>setBlock(e.target.value)}><option value="fresh">Replication</option><option value="repeat">Original</option></select></label>
        <label>Transfer<select value={source} onChange={e=>setSource(e.target.value)}><option value="nf_ton_iot_v2">ToN → UNSW</option><option value="nf_unsw_nb15_v2">UNSW → ToN</option></select></label>
        <label>Admission<select value={mode} onChange={e=>setMode(e.target.value)}><option>Wilson</option><option>Point</option></select></label>
      </div>
    </div>
    {group.length ? <>
      <div className="legend">{Object.entries(states).map(([s,name])=><span key={s}><i className={s}/>{name}</span>)}<span>Audit uses Wilson throughout</span></div>
      <div className="strip-wrap"><div className="strips">
        <div className="strip"><small>Split seed</small>{seeds.map(s=><button key={s} aria-pressed={current===s} onClick={()=>setSeed(s)}>{s.slice(-2)}</button>)}<small>Resumed</small></div>
        {Object.entries(labels).map(([id,name])=>{
          const items = group.filter(r=>r.policy===id)
          return <div className="strip" key={id}><strong>{name}</strong>{seeds.map(s=>{
            const r = items.find(x=>x.seed===s)
            if (!r) return <span key={s}>?</span>
            const hint = name+' · '+s+' · '+states[r.state]
            return <button key={s} className={r.state} title={hint} aria-label={hint} aria-pressed={current===s} onClick={()=>setSeed(s)}>{r.state==='failed'?'×':r.state==='withheld'?'–':''}</button>
          })}<b>{items.filter(r=>r.state!=='withheld').length} / {items.length}</b></div>
        })}
      </div></div>
      <div className="readout" aria-live="polite"><label>Inspect seed<select value={current} onChange={e=>setSeed(e.target.value)}>{seeds.map(s=><option key={s}>{s}</option>)}</select></label>
        {group.filter(r=>r.seed===current).map(r=><div key={r.policy}><strong>{labels[r.policy]}</strong><span><i className={r.state}/>{states[r.state]}</span>
          {r.action && <small>{r.action==='compact_retraining'?'Tree':r.action==='recalibration'?'Recalibrated':'Source'} · {r.budget} labels<br/>FPR {(+r.fpr*100).toFixed(2)}% · upper {(+r.upper*100).toFixed(2)}%</small>}</div>)}
      </div>
      <details><summary>How to read these decisions</summary><p>Each seed uses the same candidate models for every policy. Select a cell to inspect that split. Selection only uses the first half of validation. Confirm one checks its winner on the second half. Screen all allows a fallback. Pooled combines both halves.</p><p>Point admission uses the observed false-positive rate (FPR). Wilson also requires its upper confidence limit to stay at or below 10%. All other checks stay in place. The audit always applies both checks. A withheld decision leaves classification suspended.</p></details>
    </> : <p>No paired records available for this selection.</p>}
  </section>
}

export default function Home({ navigate, rows }: { navigate: (page: string) => void; rows?: Decision[] }) {
  return <section className="work">
    <div className="launch">
      <Signal/>
      <div className="launch-copy"><span><Waveform size={20}/> DETECTOR RECOVERY</span>
        <h1>When can detection resume?</h1>
        <p>Follow a detector across two network testbeds. Review a traffic shift, choose a model and check its held-out audit.</p>
        <div><button onClick={()=>navigate('lifecycle')}><Play weight="fill"/>Open guided session</button>
        <button onClick={()=>navigate('monitor')}>Replay traffic <ArrowRight/></button></div>
      </div>
    </div>
    <div className="subline"><h2>Validation results</h2><button onClick={()=>navigate('recovery')}>All evidence <ArrowRight/></button></div>
    {rows ? <Decisions rows={rows}/> : <p role="status">Waiting for local evidence…</p>}
  </section>
}
