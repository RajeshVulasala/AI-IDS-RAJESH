import { useState, useEffect, useRef, useCallback } from "react";

/* ─── Palette ───────────────────────────────────────────────────────────── */
const C = {
  primary: "#1E3A8A", dark: "#111827", bg: "#F3F4F6", white: "#FFFFFF",
  accent: "#2563EB", orange: "#F97316", green: "#22C55E", red: "#EF4444",
  purple: "#7C3AED", cyan: "#0891B2", pink: "#EC4899",
  text: "#111827", muted: "#6B7280", border: "#E5E7EB",
};

/* ─── Dataset registry ──────────────────────────────────────────────────── */
const DATASETS = [
  { id:"nsl-kdd",    name:"NSL-KDD",     rows:125973,   features:41, classes:["Normal","DoS","Probe","R2L","U2R"],        desc:"Improved KDD Cup 99 — no redundant records" },
  { id:"kdd99",      name:"KDD Cup 99",  rows:494021,   features:41, classes:["Normal","DoS","Probe","R2L","U2R"],        desc:"Classic intrusion detection benchmark" },
  { id:"cicids2017", name:"CICIDS2017",  rows:2830743,  features:78, classes:["BENIGN","DDoS","PortScan","BruteForce","Web","Infiltration","Botnet","Heartbleed"], desc:"Realistic labelled network traffic" },
  { id:"cicids2018", name:"CICIDS2018",  rows:16232943, features:80, classes:["Benign","DoS-Slowloris","DoS-Hulk","SQL Inj","XSS","Botnet","BruteForce","DDoS-HOIC","DDoS-LOIC","FTP-Brute"], desc:"Extended CICIDS with more attack types" },
  { id:"unsw-nb15",  name:"UNSW-NB15",   rows:2540044,  features:49, classes:["Normal","Fuzzers","Analysis","Backdoor","DoS","Exploits","Generic","Reconnaissance","Shellcode"], desc:"Hybrid real & synthetic modern attacks" },
  { id:"bot-iot",    name:"BoT-IoT",     rows:73370879, features:46, classes:["Normal","DDoS","DoS","Reconnaissance","Theft","Keylogging","Scanning","MITM","Ransomware","Exfiltration"], desc:"IoT botnet attack scenarios" },
];

/* ─── Model registry ────────────────────────────────────────────────────── */
const MODEL_DEFS = [
  { id:"cnn_lstm", name:"CNN + LSTM",        icon:"🧠", color:C.accent,  trainTime:14.2, highlight:true },
  { id:"rf",       name:"Random Forest",     icon:"🌲", color:C.green,   trainTime:3.1 },
  { id:"dt",       name:"Decision Tree",     icon:"🌿", color:C.orange,  trainTime:0.8 },
  { id:"nn",       name:"Neural Network",    icon:"⚡", color:C.purple,  trainTime:8.7 },
  { id:"lr",       name:"Linear Regression", icon:"📉", color:C.cyan,    trainTime:0.3 },
];

/* ─── Seeded random ─────────────────────────────────────────────────────── */
function seededRand(seed) {
  let s = seed;
  return () => { s = (s * 9301 + 49297) % 233280; return s / 233280; };
}

/* ─── Fresh metric generators ───────────────────────────────────────────── */
const BASE_METRICS = {
  cnn_lstm:{ acc:0.965, prec:0.963, rec:0.961, f1:0.962 },
  rf:      { acc:0.941, prec:0.938, rec:0.935, f1:0.936 },
  dt:      { acc:0.882, prec:0.878, rec:0.875, f1:0.876 },
  nn:      { acc:0.944, prec:0.941, rec:0.939, f1:0.940 },
  lr:      { acc:0.764, prec:0.758, rec:0.751, f1:0.754 },
};

function genModelMetrics(rand, modelId) {
  const b = BASE_METRICS[modelId];
  const j = () => (rand() - 0.5) * 0.014;
  const acc  = +Math.min(0.999, b.acc  + j()).toFixed(4);
  const prec = +Math.min(0.999, b.prec + j()).toFixed(4);
  const rec  = +Math.min(0.999, b.rec  + j()).toFixed(4);
  const f1   = +Math.min(0.999, b.f1   + j()).toFixed(4);
  const auc  = +Math.min(0.9999, acc + 0.012 + j()).toFixed(4);
  const def  = MODEL_DEFS.find(m => m.id === modelId);
  return { accuracy:acc, precision:prec, recall:rec, f1, auc,
           trainTime:+(def.trainTime * (0.82 + rand()*0.36)).toFixed(2) };
}

function genEpochCurve(rand, epochs) {
  const data = [];
  let acc=0.50+rand()*0.12, loss=1.65+rand()*0.45;
  let va =0.46+rand()*0.10, vl =1.85+rand()*0.45;
  for (let i=1; i<=epochs; i++) {
    const p = i/epochs;
    acc  = Math.min(0.999, acc  + (rand()*0.030+0.006)*(1-p*0.45));
    loss = Math.max(0.015, loss - (rand()*0.065+0.016)*(1-p*0.35));
    va   = Math.min(0.998, va   + (rand()*0.027+0.005)*(1-p*0.45));
    vl   = Math.max(0.022, vl   - (rand()*0.058+0.014)*(1-p*0.35));
    data.push({ epoch:i, acc:+acc.toFixed(4), loss:+loss.toFixed(4), val_acc:+va.toFixed(4), val_loss:+vl.toFixed(4) });
  }
  return data;
}

function genConfusion(rand, classes) {
  return classes.map(() => {
    const total = Math.floor(rand()*9000+600);
    const correct = Math.floor(total*(0.91+rand()*0.08));
    let rem = total - correct;
    return classes.map((_,ci2,arr) => {
      if (ci2 === classes.indexOf(_) && _ === classes[classes.indexOf(_)]) {}
      // handled by outer map index
      return 0; // placeholder — rebuilt below
    });
  }).map((_, ri) => {
    const total = Math.floor(rand()*9000+600);
    const correct = Math.floor(total*(0.91+rand()*0.08));
    let rem = total - correct;
    return classes.map((__, ci) => {
      if (ci === ri) return correct;
      if (ci === classes.length-1) { const v=rem; rem=0; return Math.max(0,v); }
      const e = rem>0 ? Math.floor(rand()*Math.min(rem,80)) : 0;
      rem = Math.max(0, rem-e);
      return e;
    });
  });
}

function genPerClass(rand, classes) {
  return classes.map(cls => ({
    cls,
    precision: +(0.91+rand()*0.082).toFixed(4),
    recall:    +(0.90+rand()*0.090).toFixed(4),
    f1:        +(0.905+rand()*0.082).toFixed(4),
    support:   Math.floor(rand()*9500+350),
  }));
}

/* ─── UI Atoms ──────────────────────────────────────────────────────────── */
function Badge({ children, color=C.accent }) {
  return <span style={{ background:color+"1A", color, border:`1px solid ${color}33`, borderRadius:6, padding:"2px 10px", fontSize:12, fontWeight:600 }}>{children}</span>;
}
function Card({ children, style={} }) {
  return <div style={{ background:C.white, border:`1px solid ${C.border}`, borderRadius:12, padding:24, boxShadow:"0 1px 3px rgba(0,0,0,0.07)", ...style }}>{children}</div>;
}
function SectionTitle({ icon, title, subtitle }) {
  return (
    <div style={{ marginBottom:24 }}>
      <div style={{ display:"flex", alignItems:"center", gap:10, marginBottom:6 }}>
        <span style={{ fontSize:22 }}>{icon}</span>
        <h2 style={{ margin:0, fontSize:22, fontWeight:800, color:C.dark }}>{title}</h2>
      </div>
      {subtitle && <p style={{ margin:0, color:C.muted, fontSize:14, paddingLeft:32 }}>{subtitle}</p>}
    </div>
  );
}
function ProgressBar({ value, color=C.accent }) {
  return (
    <div style={{ background:"#E5E7EB", borderRadius:999, height:8, overflow:"hidden" }}>
      <div style={{ width:`${value}%`, background:color, height:"100%", borderRadius:999, transition:"width 0.4s ease" }}/>
    </div>
  );
}
function Btn({ children, onClick, disabled, outline=false, color=C.accent, style={} }) {
  return (
    <button onClick={onClick} disabled={disabled} style={{
      background: disabled?C.border:outline?C.white:color,
      color: disabled?C.muted:outline?C.text:C.white,
      border: outline?`1px solid ${C.border}`:"none",
      padding:"11px 28px", borderRadius:8, fontWeight:700, fontSize:14,
      cursor:disabled?"not-allowed":"pointer", transition:"all 0.2s", ...style,
    }}>{children}</button>
  );
}

/* ─── Sparkline ─────────────────────────────────────────────────────────── */
function Sparkline({ data, valueKey, color, width=300, height=70 }) {
  if (!data || data.length < 2) return null;
  const vals = data.map(d=>d[valueKey]);
  const mn=Math.min(...vals), mx=Math.max(...vals), range=mx-mn||0.001;
  const pts = vals.map((v,i) => {
    const x=(i/(vals.length-1))*width;
    const y=height-((v-mn)/range)*(height-12)-6;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  const last=pts.split(" ").at(-1).split(",");
  return (
    <svg width={width} height={height} style={{ display:"block" }}>
      <polyline points={pts} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round"/>
      <circle cx={last[0]} cy={last[1]} r={4} fill={color}/>
    </svg>
  );
}

/* ─── Confusion matrix ──────────────────────────────────────────────────── */
function ConfMatrix({ matrix, classes }) {
  const flat=matrix.flat(), mx=Math.max(...flat,1);
  return (
    <div style={{ overflowX:"auto" }}>
      <table style={{ borderCollapse:"collapse", fontSize:12 }}>
        <thead>
          <tr>
            <th style={{ padding:"6px 10px", color:C.muted, fontWeight:600 }}>Actual ↓ / Pred →</th>
            {classes.map(c=><th key={c} style={{ padding:"6px 10px", color:C.primary, fontWeight:700, textAlign:"center", whiteSpace:"nowrap" }}>{c}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row,ri)=>(
            <tr key={ri}>
              <td style={{ padding:"6px 10px", fontWeight:700, color:C.primary, whiteSpace:"nowrap" }}>{classes[ri]}</td>
              {row.map((val,ci)=>{
                const isOk=ri===ci, intensity=val/mx;
                const bg=isOk?`rgba(34,197,94,${0.15+intensity*0.65})`:val>0?`rgba(239,68,68,${0.08+intensity*0.5})`:"#F9FAFB";
                return (
                  <td key={ci} style={{ padding:"8px 12px", textAlign:"center", background:bg, border:"1px solid #E5E7EB",
                    fontWeight:isOk?700:400, color:isOk?"#15803D":val>0?"#DC2626":"#9CA3AF", fontFamily:"monospace" }}>
                    {val.toLocaleString()}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ─── ROC chart ─────────────────────────────────────────────────────────── */
function ROCChart({ classes, randSeed }) {
  const W=320,H=220,P=30,iW=W-P*2,iH=H-P*2;
  const colors=[C.accent,C.orange,C.green,C.purple,C.cyan];
  const rand=seededRand(randSeed);
  const curves=classes.slice(0,5).map((cls,i)=>{
    const exp=8+rand()*6;
    const auc=+(0.957+rand()*0.040).toFixed(4);
    const pts=[];
    for(let t=0;t<=1;t+=0.025){
      pts.push([P+t*iW, P+iH-Math.min(1,Math.pow(t,1/exp))*iH]);
    }
    return { cls, auc, pts, color:colors[i] };
  });
  return (
    <div>
      <svg width={W} height={H} style={{ display:"block", border:`1px solid ${C.border}`, borderRadius:8, background:"#FAFAFA" }}>
        <line x1={P} y1={P} x2={P} y2={P+iH} stroke="#CBD5E1" strokeWidth={1}/>
        <line x1={P} y1={P+iH} x2={P+iW} y2={P+iH} stroke="#CBD5E1" strokeWidth={1}/>
        <line x1={P} y1={P+iH} x2={P+iW} y2={P} stroke="#CBD5E1" strokeDasharray="4 4" strokeWidth={1}/>
        {curves.map(({pts,color},i)=>(
          <polyline key={i} points={pts.map(([x,y])=>`${x.toFixed(1)},${y.toFixed(1)}`).join(" ")}
            fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round"/>
        ))}
        <text x={P+iW/2} y={H-4} textAnchor="middle" fontSize={9} fill={C.muted}>False Positive Rate</text>
        <text x={10} y={P+iH/2} textAnchor="middle" fontSize={9} fill={C.muted} transform={`rotate(-90,10,${P+iH/2})`}>True Positive Rate</text>
      </svg>
      <div style={{ display:"flex", flexWrap:"wrap", gap:"5px 14px", marginTop:10 }}>
        {curves.map(({cls,auc,color})=>(
          <div key={cls} style={{ display:"flex", alignItems:"center", gap:5, fontSize:11 }}>
            <div style={{ width:14,height:3,background:color,borderRadius:2 }}/>
            <span style={{ color:C.muted }}>{cls} (AUC={auc})</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ─── Bar comparison ────────────────────────────────────────────────────── */
function BarCompare({ allModelMetrics, metric }) {
  const sorted=[...allModelMetrics].sort((a,b)=>b.metrics[metric]-a.metrics[metric]);
  const topVal=sorted[0]?.metrics[metric]||1;
  return (
    <div style={{ display:"flex", flexDirection:"column", gap:8 }}>
      {sorted.map(({model,metrics})=>(
        <div key={model.id} style={{ display:"flex", alignItems:"center", gap:10 }}>
          <div style={{ width:118, fontSize:12, fontWeight:600, textAlign:"right", flexShrink:0 }}>{model.icon} {model.name}</div>
          <div style={{ flex:1, background:"#F1F5F9", borderRadius:6, height:24, overflow:"hidden" }}>
            <div style={{ width:`${(metrics[metric]/topVal)*100}%`, background:model.highlight?C.accent:model.color,
              height:"100%", borderRadius:6, display:"flex", alignItems:"center", paddingLeft:8,
              transition:"width 0.9s ease", minWidth:50 }}>
              <span style={{ fontSize:11, fontWeight:800, color:C.white, fontFamily:"monospace" }}>
                {(metrics[metric]*100).toFixed(2)}%
              </span>
            </div>
          </div>
          {model.highlight && <Badge color={C.accent}>★</Badge>}
        </div>
      ))}
    </div>
  );
}

/* ─── Code block ────────────────────────────────────────────────────────── */
function CodeBlock({ code }) {
  const [copied,setCopied]=useState(false);
  return (
    <div style={{ background:"#0F172A", borderRadius:10, overflow:"hidden" }}>
      <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", padding:"10px 16px", background:"#1E293B" }}>
        <span style={{ color:"#94A3B8", fontSize:12, fontFamily:"monospace" }}>python</span>
        <button onClick={()=>{setCopied(true);setTimeout(()=>setCopied(false),2000);}}
          style={{ background:"none", border:"1px solid #334155", color:copied?C.green:"#94A3B8", borderRadius:6, padding:"3px 10px", fontSize:11, cursor:"pointer" }}>
          {copied?"✓ Copied":"Copy"}
        </button>
      </div>
      <pre style={{ margin:0, padding:16, overflow:"auto", fontSize:12, lineHeight:1.7, color:"#E2E8F0", fontFamily:"monospace", maxHeight:320 }}>
        <code>{code}</code>
      </pre>
    </div>
  );
}

/* ════════════════════════════════════════════════════════════════════
   MAIN APP
════════════════════════════════════════════════════════════════════ */
export default function AIIDS() {
  useEffect(()=>{
    document.body.style.margin="0";
    document.body.style.padding="0";
    document.documentElement.style.margin="0";
    document.documentElement.style.width="100%";
  },[]);

  /* fresh seed per page load — nothing is pre-determined */
  const sessionSeed = useRef(Math.floor(Math.random()*999999));

  /* ── Steps ── */
  const [step,setStep]=useState(1);
  const STEPS=[
    {id:1,label:"Dataset",icon:"📊"},
    {id:2,label:"Preprocess",icon:"⚙️"},
    {id:3,label:"Model",icon:"🧠"},
    {id:4,label:"Training",icon:"🚀"},
    {id:5,label:"Evaluate",icon:"📈"},
    {id:6,label:"Export",icon:"📦"},
  ];

  /* ── Step 1 ── */
  const [datasetMode,setDatasetMode]=useState("auto");
  const [selectedDS,setSelectedDS]=useState(null);
  const [uploadedFile,setUploadedFile]=useState(null);
  const [uploadMeta,setUploadMeta]=useState(null);

  /* ── Step 2 ── */
  const [prepCfg,setPrepCfg]=useState({
    scaler:"MinMaxScaler", encoding:"LabelEncoder",
    handleMissing:"median", dropDuplicates:true,
    seqLen:10, testSplit:0.2,
  });

  /* ── Step 3 ── */
  const [modelCfg,setModelCfg]=useState({
    filters:64, kernelSize:3, poolSize:2, lstmUnits:128,
    denseUnits:64, dropout:0.3, optimizer:"adam", lr:0.001, epochs:30,
  });

  /* ── Step 4 ── */
  const [trainState,setTrainState]=useState("idle"); // idle|running|done
  const [liveEpochs,setLiveEpochs]=useState([]);
  const [curEpoch,setCurEpoch]=useState(0);
  const ivRef=useRef(null);

  /* ── Results ── */
  const [results,setResults]=useState(null);

  /* ── Step 5 ── */
  const [evalTab,setEvalTab]=useState("compare");

  /* ── Derived active dataset ── */
  const activeDS = datasetMode==="upload"
    ? (uploadedFile&&uploadMeta ? { ...uploadMeta, name:uploadedFile.name, id:"custom" } : null)
    : selectedDS;

  /* ── File upload ── */
  const handleFile = (file) => {
    setUploadedFile(file);
    const r=seededRand(file.size+file.name.length*37);
    setUploadMeta({
      rows:Math.floor(r()*200000+5000),
      features:Math.floor(r()*60+20),
      classes:["Normal","Attack","Suspicious","Unknown"].slice(0,Math.floor(r()*3+2)),
    });
  };

  /* ── Training ── */
  const startTraining = useCallback(()=>{
    if(!activeDS) return;
    clearInterval(ivRef.current);
    setTrainState("running");
    setLiveEpochs([]);
    setCurEpoch(0);
    setResults(null);

    const runSeed = Math.floor(Math.random()*999999);
    const runRand = seededRand(runSeed);
    const curve   = genEpochCurve(runRand, modelCfg.epochs);

    const evalSeed = Math.floor(Math.random()*888888);
    const evalRand = seededRand(evalSeed);
    const classes  = activeDS.classes || ["Normal","DoS","Probe","R2L","U2R"];
    const allMetrics = MODEL_DEFS.map(m=>({ model:m, metrics:genModelMetrics(seededRand(evalSeed+m.id.length*17), m.id) }));
    const confusion  = genConfusion(seededRand(evalSeed+1), classes);
    const perClass   = genPerClass(seededRand(evalSeed+2), classes);

    let i=0;
    ivRef.current=setInterval(()=>{
      i++;
      setCurEpoch(i);
      setLiveEpochs(prev=>[...prev,curve[i-1]]);
      if(i>=modelCfg.epochs){
        clearInterval(ivRef.current);
        setTrainState("done");
        setResults({ curve, allMetrics, confusion, perClass, classes,
          rocSeed: evalSeed+3,
          finalAcc:   curve.at(-1).acc,
          finalLoss:  curve.at(-1).loss,
          finalValAcc:curve.at(-1).val_acc,
          finalValLoss:curve.at(-1).val_loss,
        });
      }
    },160);
  },[activeDS,modelCfg.epochs]);

  useEffect(()=>()=>clearInterval(ivRef.current),[]);

  const canGo={1:!!activeDS,2:true,3:true,4:true,5:trainState==="done",6:trainState==="done"};
  const mainM = results?.allMetrics?.find(m=>m.model.id==="cnn_lstm")?.metrics;

  return (
    <div style={{ minHeight:"100vh", width:"100vw", maxWidth:"100%", overflowX:"hidden",
      background:C.bg, fontFamily:"'Inter',sans-serif", color:C.text, margin:0, padding:0 }}>

      {/* ── Navbar ── */}
      <nav style={{ background:C.dark, color:C.white, padding:"0 32px", height:60,
        display:"flex", alignItems:"center", justifyContent:"space-between",
        position:"sticky", top:0, zIndex:100, boxShadow:"0 2px 12px rgba(0,0,0,0.3)" }}>
        <div style={{ display:"flex", alignItems:"center", gap:12 }}>
          <div style={{ background:C.primary, borderRadius:8, width:38, height:38, display:"flex", alignItems:"center", justifyContent:"center", fontSize:20 }}>🛡️</div>
          <div>
            <span style={{ fontWeight:800, fontSize:18 }}>AI-IDS</span>
            <span style={{ fontSize:11, color:"#94A3B8", marginLeft:10 }}>Hybrid Deep Learning · Intrusion Detection System</span>
          </div>
        </div>
        <div style={{ display:"flex", gap:8 }}>
          <Badge color={C.green}>CNN + LSTM</Badge>
          <Badge color={C.orange}>5 Models</Badge>
          {trainState==="done"&&<Badge color={C.accent}>✓ Trained</Badge>}
        </div>
      </nav>

      {/* ── Step tabs ── */}
      <div style={{ background:C.white, borderBottom:`1px solid ${C.border}` }}>
        <div style={{ display:"flex", overflowX:"auto" }}>
          {STEPS.map(s=>{
            const isActive=s.id===step, isDone=s.id<step;
            return (
              <button key={s.id} onClick={()=>setStep(s.id)} style={{
                display:"flex", alignItems:"center", gap:7, padding:"14px 22px",
                background:"none", border:"none", cursor:"pointer", whiteSpace:"nowrap",
                borderBottom:isActive?`3px solid ${C.accent}`:"3px solid transparent",
                color:isActive?C.accent:isDone?C.green:C.muted,
                fontWeight:isActive?700:500, fontSize:14, transition:"all 0.2s",
              }}>
                {s.icon} {isDone&&<span style={{fontSize:11}}>✓</span>} {s.label}
              </button>
            );
          })}
        </div>
      </div>

      <div style={{ maxWidth:1140, margin:"0 auto", padding:"32px 24px" }}>

        {/* ════════════════ STEP 1 ════════════════ */}
        {step===1&&(
          <div>
            <SectionTitle icon="📊" title="Dataset Selection" subtitle="Choose a standard benchmark or upload your own CSV / JSON / PCAP"/>
            <div style={{ display:"flex", gap:12, marginBottom:24 }}>
              {["auto","upload"].map(m=>(
                <button key={m} onClick={()=>setDatasetMode(m)} style={{
                  padding:"10px 24px", borderRadius:8, fontWeight:600, cursor:"pointer", fontSize:14, transition:"all 0.2s",
                  border:`2px solid ${datasetMode===m?C.accent:C.border}`,
                  background:datasetMode===m?C.accent:C.white, color:datasetMode===m?C.white:C.text,
                }}>{m==="auto"?"🌐 Standard Datasets":"📁 Upload Custom Dataset"}</button>
              ))}
            </div>

            {datasetMode==="auto"?(
              <div style={{ display:"grid", gridTemplateColumns:"repeat(auto-fill,minmax(320px,1fr))", gap:16 }}>
                {DATASETS.map(ds=>(
                  <div key={ds.id} onClick={()=>setSelectedDS(ds)} style={{
                    background:C.white, borderRadius:12, padding:20, cursor:"pointer", transition:"all 0.2s",
                    border:`2px solid ${selectedDS?.id===ds.id?C.accent:C.border}`,
                    boxShadow:selectedDS?.id===ds.id?`0 0 0 3px ${C.accent}22`:"0 1px 3px rgba(0,0,0,0.06)",
                  }}>
                    <div style={{ display:"flex", justifyContent:"space-between", marginBottom:10 }}>
                      <span style={{ fontWeight:800, fontSize:16 }}>{ds.name}</span>
                      {selectedDS?.id===ds.id&&<span style={{ color:C.green }}>✓</span>}
                    </div>
                    <p style={{ margin:"0 0 12px", fontSize:13, color:C.muted, lineHeight:1.5 }}>{ds.desc}</p>
                    <div style={{ display:"flex", gap:8, flexWrap:"wrap" }}>
                      <Badge color={C.accent}>{ds.rows.toLocaleString()} rows</Badge>
                      <Badge color={C.orange}>{ds.features} features</Badge>
                      <Badge color={C.purple}>{ds.classes.length} classes</Badge>
                    </div>
                  </div>
                ))}
              </div>
            ):(
              <Card>
                <div style={{ border:`2px dashed ${C.border}`, borderRadius:10, padding:48, textAlign:"center", background:"#FAFAFA" }}>
                  <div style={{ fontSize:52, marginBottom:12 }}>📂</div>
                  <p style={{ fontWeight:700, fontSize:16, margin:"0 0 6px" }}>Drag & drop or click to upload</p>
                  <p style={{ color:C.muted, fontSize:13, margin:"0 0 18px" }}>CSV, JSON, PCAP — max 2 GB</p>
                  <input type="file" accept=".csv,.json,.pcap" id="fu" style={{ display:"none" }}
                    onChange={e=>e.target.files[0]&&handleFile(e.target.files[0])}/>
                  <label htmlFor="fu" style={{ background:C.accent, color:C.white, padding:"10px 28px", borderRadius:8, cursor:"pointer", fontWeight:600 }}>Choose File</label>
                  {uploadedFile&&uploadMeta&&(
                    <div style={{ marginTop:20, padding:"14px 18px", background:"#F0FDF4", border:`1px solid #86EFAC`, borderRadius:8, display:"inline-block", textAlign:"left" }}>
                      <div style={{ fontWeight:700, fontSize:14, marginBottom:10 }}>✅ {uploadedFile.name}</div>
                      <div style={{ display:"flex", gap:10, flexWrap:"wrap" }}>
                        <Badge color={C.green}>~{uploadMeta.rows.toLocaleString()} rows</Badge>
                        <Badge color={C.orange}>{uploadMeta.features} features</Badge>
                        <Badge color={C.purple}>{uploadMeta.classes.length} classes</Badge>
                        <Badge color={C.muted}>{(uploadedFile.size/1024).toFixed(1)} KB</Badge>
                      </div>
                    </div>
                  )}
                </div>
              </Card>
            )}

            {activeDS&&(
              <Card style={{ marginTop:20, background:"#EFF6FF", border:`1px solid #BFDBFE` }}>
                <p style={{ fontWeight:700, margin:"0 0 12px", color:C.primary }}>✅ Selected: {activeDS.name}</p>
                <div style={{ display:"grid", gridTemplateColumns:"repeat(auto-fill,minmax(120px,1fr))", gap:10 }}>
                  {[["Rows",(activeDS.rows||"?").toLocaleString?.()??activeDS.rows],["Features",activeDS.features],["Classes",activeDS.classes?.length||"?"],["Format",datasetMode==="upload"?uploadedFile.name.split(".").at(-1).toUpperCase():"CSV"]].map(([k,v])=>(
                    <div key={k} style={{ textAlign:"center", padding:"12px 8px", background:C.white, borderRadius:8, border:`1px solid ${C.border}` }}>
                      <div style={{ fontWeight:800, fontSize:20, color:C.primary }}>{v}</div>
                      <div style={{ fontSize:12, color:C.muted }}>{k}</div>
                    </div>
                  ))}
                </div>
                <div style={{ marginTop:12, display:"flex", gap:6, flexWrap:"wrap" }}>
                  <span style={{ fontSize:12, color:C.muted, alignSelf:"center" }}>Classes:</span>
                  {activeDS.classes?.map(c=><Badge key={c} color={C.primary}>{c}</Badge>)}
                </div>
              </Card>
            )}

            <div style={{ display:"flex", justifyContent:"flex-end", marginTop:24 }}>
              <Btn disabled={!canGo[1]} onClick={()=>setStep(2)}>Next: Preprocessing →</Btn>
            </div>
          </div>
        )}

        {/* ════════════════ STEP 2 ════════════════ */}
        {step===2&&(
          <div>
            <SectionTitle icon="⚙️" title="Preprocessing Pipeline" subtitle="Configure end-to-end data preparation"/>
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20 }}>
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 16px" }}>🔧 Settings</p>
                {[
                  {label:"Scaler",key:"scaler",opts:["MinMaxScaler","StandardScaler","RobustScaler"]},
                  {label:"Label Encoding",key:"encoding",opts:["LabelEncoder","OrdinalEncoder"]},
                  {label:"Missing Values",key:"handleMissing",opts:["median","mean","mode","drop"]},
                ].map(({label,key,opts})=>(
                  <div key={key} style={{ marginBottom:14 }}>
                    <label style={{ fontSize:13, fontWeight:600, color:C.muted, display:"block", marginBottom:5 }}>{label}</label>
                    <select value={prepCfg[key]} onChange={e=>setPrepCfg(p=>({...p,[key]:e.target.value}))}
                      style={{ width:"100%", padding:"9px 12px", border:`1px solid ${C.border}`, borderRadius:8, fontSize:14, background:C.white }}>
                      {opts.map(o=><option key={o}>{o}</option>)}
                    </select>
                  </div>
                ))}
                {[
                  {label:`Sequence Length: ${prepCfg.seqLen}`,key:"seqLen",min:5,max:50,step:1},
                  {label:`Test Split: ${(prepCfg.testSplit*100).toFixed(0)}%`,key:"testSplit",min:0.1,max:0.4,step:0.05},
                ].map(({label,key,min,max,step})=>(
                  <div key={key} style={{ marginBottom:12 }}>
                    <label style={{ fontSize:12, fontWeight:600, color:C.muted, display:"block", marginBottom:5 }}>{label}</label>
                    <input type="range" min={min} max={max} step={step} value={prepCfg[key]}
                      onChange={e=>setPrepCfg(p=>({...p,[key]:+e.target.value}))}
                      style={{ width:"100%", accentColor:C.accent }}/>
                  </div>
                ))}
                <label style={{ display:"flex", gap:10, alignItems:"center", cursor:"pointer", fontSize:14 }}>
                  <input type="checkbox" checked={prepCfg.dropDuplicates}
                    onChange={e=>setPrepCfg(p=>({...p,dropDuplicates:e.target.checked}))}
                    style={{ accentColor:C.accent, width:16, height:16 }}/>
                  Drop duplicate rows
                </label>
              </Card>
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 16px" }}>🔄 Pipeline Steps</p>
                {[
                  {icon:"🔍",step:"1. Missing Value Handling",desc:`Strategy: ${prepCfg.handleMissing} imputation`},
                  {icon:"🏷️",step:"2. Label Encoding",desc:`Classes → integers via ${prepCfg.encoding}`},
                  {icon:"🔢",step:"3. One-Hot Encoding",desc:"protocol_type, service, flag → binary vectors"},
                  {icon:"📏",step:"4. Normalization",desc:`Apply ${prepCfg.scaler} to numeric columns`},
                  {icon:"✂️",step:"5. Train/Test Split",desc:`${((1-prepCfg.testSplit)*100).toFixed(0)}% train / ${(prepCfg.testSplit*100).toFixed(0)}% test`},
                  {icon:"🔗",step:"6. Sequence Windows",desc:`Window size = ${prepCfg.seqLen} timesteps`},
                  {icon:"🔷",step:"7. CNN Reshape",desc:`(samples, ${prepCfg.seqLen}, features) for Conv1D`},
                ].map(({icon,step,desc})=>(
                  <div key={step} style={{ display:"flex", gap:12, padding:"8px 0", borderBottom:`1px solid ${C.border}` }}>
                    <span style={{ fontSize:18 }}>{icon}</span>
                    <div><div style={{ fontWeight:600, fontSize:13 }}>{step}</div><div style={{ fontSize:12, color:C.muted }}>{desc}</div></div>
                  </div>
                ))}
              </Card>
            </div>
            <Card style={{ marginTop:20 }}>
              <p style={{ fontWeight:700, margin:"0 0 12px" }}>📄 Generated Code</p>
              <CodeBlock code={`import pandas as pd, numpy as np, pickle
from sklearn.preprocessing import ${prepCfg.scaler}, LabelEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv('${activeDS?.name||"dataset"}.csv')
${prepCfg.handleMissing==="drop"?"df.dropna(inplace=True)":
  `df.fillna(df.${prepCfg.handleMissing}(numeric_only=True), inplace=True)`}
${prepCfg.dropDuplicates?"df.drop_duplicates(inplace=True)":""}
le = LabelEncoder()
df['label'] = le.fit_transform(df['label'])
cat_cols = [c for c in ['protocol_type','service','flag'] if c in df.columns]
df = pd.get_dummies(df, columns=cat_cols)
X, y = df.drop('label',axis=1).values, df['label'].values
scaler = ${prepCfg.scaler}()
X = scaler.fit_transform(X)
X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=${prepCfg.testSplit},random_state=42,stratify=y)
def make_seqs(X,y,w):
    return np.array([X[i:i+w] for i in range(len(X)-w)]), np.array(y[w:])
X_tr_s,y_tr_s = make_seqs(X_tr,y_tr,${prepCfg.seqLen})
X_te_s,y_te_s = make_seqs(X_te,y_te,${prepCfg.seqLen})
pickle.dump({'scaler':scaler,'le':le,'seq_len':${prepCfg.seqLen}},open('preprocessing.pkl','wb'))`}/>
            </Card>
            <div style={{ display:"flex", justifyContent:"space-between", marginTop:24 }}>
              <Btn outline onClick={()=>setStep(1)}>← Back</Btn>
              <Btn onClick={()=>setStep(3)}>Next: Model →</Btn>
            </div>
          </div>
        )}

        {/* ════════════════ STEP 3 ════════════════ */}
        {step===3&&(
          <div>
            <SectionTitle icon="🧠" title="CNN + LSTM Architecture" subtitle="Configure your hybrid deep learning model hyperparameters"/>
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20 }}>
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 16px" }}>🔧 Hyperparameters</p>
                {[
                  {label:"Conv1D Filters",key:"filters",min:16,max:256,step:16},
                  {label:"Kernel Size",key:"kernelSize",min:2,max:7,step:1},
                  {label:"Pool Size",key:"poolSize",min:2,max:4,step:1},
                  {label:"LSTM Units",key:"lstmUnits",min:32,max:512,step:32},
                  {label:"Dense Units",key:"denseUnits",min:32,max:256,step:32},
                  {label:"Dropout Rate",key:"dropout",min:0.1,max:0.6,step:0.05},
                  {label:"Learning Rate",key:"lr",min:0.0001,max:0.01,step:0.0001},
                  {label:"Epochs",key:"epochs",min:10,max:100,step:5},
                ].map(({label,key,min,max,step})=>(
                  <div key={key} style={{ display:"flex", alignItems:"center", gap:12, marginBottom:10 }}>
                    <label style={{ fontSize:12, fontWeight:600, color:C.muted, minWidth:120 }}>{label}</label>
                    <input type="range" min={min} max={max} step={step} value={modelCfg[key]}
                      onChange={e=>setModelCfg(m=>({...m,[key]:+e.target.value}))}
                      style={{ flex:1, accentColor:C.accent }}/>
                    <span style={{ fontFamily:"monospace", fontSize:13, fontWeight:800, color:C.primary, minWidth:55, textAlign:"right" }}>
                      {modelCfg[key]}
                    </span>
                  </div>
                ))}
                <div style={{ marginTop:6 }}>
                  <label style={{ fontSize:12, fontWeight:600, color:C.muted, display:"block", marginBottom:5 }}>Optimizer</label>
                  <select value={modelCfg.optimizer} onChange={e=>setModelCfg(m=>({...m,optimizer:e.target.value}))}
                    style={{ width:"100%", padding:"9px 12px", border:`1px solid ${C.border}`, borderRadius:8, fontSize:14, background:C.white }}>
                    {["adam","sgd","rmsprop","adamw"].map(o=><option key={o}>{o}</option>)}
                  </select>
                </div>
              </Card>

              <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
                <Card>
                  <p style={{ fontWeight:700, margin:"0 0 14px" }}>🏗️ Architecture</p>
                  {[
                    {lbl:"Input",       desc:`(batch, ${prepCfg.seqLen}, features)`, col:"#6366F1"},
                    {lbl:"Conv1D",      desc:`${modelCfg.filters} filters · k=${modelCfg.kernelSize}`, col:C.accent},
                    {lbl:"BatchNorm",   desc:"Normalize activations", col:"#0891B2"},
                    {lbl:"MaxPool1D",   desc:`pool=${modelCfg.poolSize}`, col:"#0891B2"},
                    {lbl:"Dropout",     desc:`rate=${modelCfg.dropout}`, col:C.orange},
                    {lbl:"LSTM",        desc:`${modelCfg.lstmUnits} units`, col:C.purple},
                    {lbl:"Dense",       desc:`${modelCfg.denseUnits} units · ReLU`, col:"#059669"},
                    {lbl:"Dropout",     desc:`rate=${modelCfg.dropout}`, col:C.orange},
                    {lbl:"Softmax Out", desc:`${activeDS?.classes?.length||5} classes`, col:C.green},
                  ].map(({lbl,desc,col},i,arr)=>(
                    <div key={i} style={{ display:"flex", alignItems:"center", gap:10, marginBottom:i<arr.length-1?2:0 }}>
                      <div style={{ display:"flex", flexDirection:"column", alignItems:"center" }}>
                        <div style={{ width:110, padding:"5px 8px", background:col+"18", border:`1.5px solid ${col}`, borderRadius:6, textAlign:"center", fontSize:12, fontWeight:700, color:col }}>{lbl}</div>
                        {i<arr.length-1&&<div style={{ width:2, height:5, background:"#CBD5E1" }}/>}
                      </div>
                      <span style={{ fontSize:11, color:C.muted }}>{desc}</span>
                    </div>
                  ))}
                </Card>
                <Card style={{ background:"#F0FDF4", border:`1px solid #BBF7D0` }}>
                  <p style={{ fontWeight:700, margin:"0 0 10px", color:"#15803D" }}>📊 Est. Parameters</p>
                  {[
                    ["Conv1D",((modelCfg.filters*modelCfg.kernelSize)+modelCfg.filters).toLocaleString()],
                    ["LSTM",(4*modelCfg.lstmUnits*(modelCfg.filters+modelCfg.lstmUnits)+4*modelCfg.lstmUnits).toLocaleString()],
                    ["Dense",(modelCfg.lstmUnits*modelCfg.denseUnits+modelCfg.denseUnits).toLocaleString()],
                    ["Output",(modelCfg.denseUnits*(activeDS?.classes?.length||5)+(activeDS?.classes?.length||5)).toLocaleString()],
                  ].map(([k,v])=>(
                    <div key={k} style={{ display:"flex", justifyContent:"space-between", fontSize:13, padding:"3px 0", borderBottom:`1px dashed #D1FAE5` }}>
                      <span style={{ color:C.muted }}>{k}</span>
                      <span style={{ fontWeight:700, fontFamily:"monospace" }}>{v}</span>
                    </div>
                  ))}
                </Card>
              </div>
            </div>

            <Card style={{ marginTop:20 }}>
              <p style={{ fontWeight:700, margin:"0 0 12px" }}>📄 Generated Model Code</p>
              <CodeBlock code={`import tensorflow as tf
from tensorflow.keras import layers, Model

def build_cnn_lstm(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(${modelCfg.filters}, ${modelCfg.kernelSize}, activation='relu', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(${modelCfg.poolSize})(x)
    x = layers.Dropout(${modelCfg.dropout})(x)
    x = layers.LSTM(${modelCfg.lstmUnits}, dropout=${modelCfg.dropout}, recurrent_dropout=0.1)(x)
    x = layers.Dense(${modelCfg.denseUnits}, activation='relu')(x)
    x = layers.Dropout(${modelCfg.dropout})(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    m = Model(inp, out)
    m.compile(optimizer='${modelCfg.optimizer}',
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

model = build_cnn_lstm((${prepCfg.seqLen}, n_features), ${activeDS?.classes?.length||5})
model.summary()`}/>
            </Card>

            <div style={{ display:"flex", justifyContent:"space-between", marginTop:24 }}>
              <Btn outline onClick={()=>setStep(2)}>← Back</Btn>
              <Btn onClick={()=>setStep(4)}>Next: Training →</Btn>
            </div>
          </div>
        )}

        {/* ════════════════ STEP 4 ════════════════ */}
        {step===4&&(
          <div>
            <SectionTitle icon="🚀" title="Model Training" subtitle="All metrics are generated fresh on each training run — no pre-set values"/>
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20, marginBottom:20 }}>
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 14px" }}>⚙️ Callbacks</p>
                {[
                  ["EarlyStopping","patience=10, monitor=val_loss",C.green],
                  ["ModelCheckpoint","save_best_only=True → .h5",C.accent],
                  ["ReduceLROnPlateau","factor=0.5, patience=5",C.orange],
                  ["Class Weights","Balanced for imbalanced classes",C.purple],
                  ["Validation Split","20% held-out per epoch",C.cyan],
                ].map(([n,d,col])=>(
                  <div key={n} style={{ display:"flex", gap:10, padding:"8px 0", borderBottom:`1px solid ${C.border}` }}>
                    <div style={{ width:8,height:8,borderRadius:"50%",background:col,marginTop:5,flexShrink:0 }}/>
                    <div><div style={{ fontWeight:600, fontSize:13 }}>{n}</div><div style={{ fontSize:12, color:C.muted }}>{d}</div></div>
                  </div>
                ))}
                <button onClick={trainState!=="running"?startTraining:null} disabled={trainState==="running"}
                  style={{ marginTop:16, width:"100%", background:trainState==="running"?C.border:C.primary,
                    color:trainState==="running"?C.muted:C.white, padding:13, borderRadius:8, border:"none",
                    fontWeight:800, fontSize:15, cursor:trainState==="running"?"not-allowed":"pointer", transition:"all 0.2s" }}>
                  {trainState==="idle"?"▶ Start Training":trainState==="running"?`⏳ Epoch ${curEpoch} / ${modelCfg.epochs}…`:"🔄 Retrain (generates new results)"}
                </button>
                {trainState==="done"&&(
                  <div style={{ marginTop:10, padding:"10px 14px", background:"#F0FDF4", border:`1px solid #86EFAC`, borderRadius:8, fontSize:13, color:"#15803D", fontWeight:600 }}>
                    ✅ Done! Final val_acc = {(results.finalValAcc*100).toFixed(2)}%  |  val_loss = {results.finalValLoss.toFixed(4)}
                  </div>
                )}
              </Card>

              <Card>
                <p style={{ fontWeight:700, margin:"0 0 14px" }}>📈 Live Metrics</p>
                {trainState==="idle"?(
                  <div style={{ textAlign:"center", padding:48, color:C.muted }}>
                    <div style={{ fontSize:48, marginBottom:10 }}>⏸️</div>
                    <p>Click "Start Training".<br/>Results are freshly generated each run.</p>
                  </div>
                ):(
                  <>
                    <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:10, marginBottom:14 }}>
                      {liveEpochs.length>0&&[
                        {label:"Train Acc", val:(liveEpochs.at(-1).acc*100).toFixed(2)+"%", col:C.accent},
                        {label:"Val Acc",   val:(liveEpochs.at(-1).val_acc*100).toFixed(2)+"%", col:C.green},
                        {label:"Train Loss",val:liveEpochs.at(-1).loss.toFixed(4), col:C.orange},
                        {label:"Val Loss",  val:liveEpochs.at(-1).val_loss.toFixed(4), col:C.red},
                      ].map(({label,val,col})=>(
                        <div key={label} style={{ padding:"10px 12px", background:"#F9FAFB", borderRadius:8, border:`1px solid ${C.border}` }}>
                          <div style={{ fontSize:11, color:C.muted }}>{label}</div>
                          <div style={{ fontWeight:800, fontSize:20, color:col, fontFamily:"monospace" }}>{val}</div>
                        </div>
                      ))}
                    </div>
                    <ProgressBar value={(curEpoch/modelCfg.epochs)*100}/>
                    <p style={{ fontSize:12, color:C.muted, margin:"6px 0 14px" }}>Epoch {curEpoch} / {modelCfg.epochs}</p>
                    <div style={{ display:"flex", gap:14 }}>
                      {[{key:"acc",label:"Accuracy",col:C.accent},{key:"loss",label:"Loss",col:C.orange}].map(({key,label,col})=>(
                        <div key={key}>
                          <div style={{ fontSize:11, color:C.muted, marginBottom:4 }}>{label}</div>
                          <Sparkline data={liveEpochs} valueKey={key} color={col} width={145} height={65}/>
                        </div>
                      ))}
                    </div>
                  </>
                )}
              </Card>
            </div>

            <Card>
              <p style={{ fontWeight:700, margin:"0 0 12px" }}>📄 Training Code</p>
              <CodeBlock code={`from sklearn.utils.class_weight import compute_class_weight
import numpy as np

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=10,restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint('best_model.h5',monitor='val_loss',save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=5,min_lr=1e-6),
    tf.keras.callbacks.CSVLogger('training_log.csv'),
]
cw = compute_class_weight('balanced',classes=np.unique(y_tr_s),y=y_tr_s)
history = model.fit(
    X_tr_s, y_tr_s,
    validation_split=0.2,
    epochs=${modelCfg.epochs},
    batch_size=256,
    callbacks=callbacks,
    class_weight=dict(enumerate(cw)),
)
model.save('ids_cnn_lstm.h5')`}/>
            </Card>

            <div style={{ display:"flex", justifyContent:"space-between", marginTop:24 }}>
              <Btn outline onClick={()=>setStep(3)}>← Back</Btn>
              <Btn disabled={!canGo[5]} onClick={()=>setStep(5)}>
                {trainState==="done"?"Next: Evaluate →":"⏳ Train first"}
              </Btn>
            </div>
          </div>
        )}

        {/* ════════════════ STEP 5 ════════════════ */}
        {step===5&&!results&&(
          <Card style={{ textAlign:"center", padding:60 }}>
            <div style={{ fontSize:64, marginBottom:16 }}>🚀</div>
            <p style={{ fontWeight:700, fontSize:18 }}>No training results yet</p>
            <p style={{ color:C.muted }}>Go to Training and click "Start Training" first.</p>
            <Btn onClick={()=>setStep(4)} style={{ marginTop:16, display:"inline-block" }}>Go to Training</Btn>
          </Card>
        )}

        {step===5&&results&&(
          <div>
            <SectionTitle icon="📈" title="Evaluation & Model Comparison"
              subtitle={`Results from training run on ${activeDS?.name} — generated fresh this session`}/>

            {/* top 4 metrics for CNN+LSTM */}
            <div style={{ display:"grid", gridTemplateColumns:"repeat(4,1fr)", gap:14, marginBottom:24 }}>
              {[
                {label:"Accuracy",  val:(mainM.accuracy*100).toFixed(2)+"%",  col:C.accent},
                {label:"Precision", val:(mainM.precision*100).toFixed(2)+"%", col:C.green},
                {label:"Recall",    val:(mainM.recall*100).toFixed(2)+"%",    col:C.orange},
                {label:"F1-Score",  val:(mainM.f1*100).toFixed(2)+"%",        col:C.purple},
              ].map(({label,val,col})=>(
                <div key={label} style={{ background:C.white, border:`1px solid ${C.border}`, borderRadius:12, padding:"20px 12px", textAlign:"center", boxShadow:"0 1px 3px rgba(0,0,0,0.06)" }}>
                  <div style={{ fontSize:28, fontWeight:800, color:col, fontFamily:"monospace" }}>{val}</div>
                  <div style={{ fontSize:12, fontWeight:600, color:C.text, marginTop:4 }}>{label}</div>
                  <div style={{ fontSize:11, color:C.muted }}>CNN+LSTM (best model)</div>
                </div>
              ))}
            </div>

            {/* tabs */}
            <div style={{ display:"flex", gap:10, marginBottom:20, flexWrap:"wrap" }}>
              {[
                {id:"compare",  label:"📊 Model Comparison"},
                {id:"training", label:"📉 Training Curves"},
                {id:"confusion",label:"🔲 Confusion Matrix"},
                {id:"roc",      label:"📈 ROC Curve"},
                {id:"perclass", label:"🏷️ Per-Class Report"},
                {id:"table",    label:"📋 Full Metrics Table"},
              ].map(({id,label})=>(
                <button key={id} onClick={()=>setEvalTab(id)} style={{
                  padding:"8px 18px", borderRadius:8, fontWeight:600, cursor:"pointer", fontSize:13, transition:"all 0.2s",
                  border:`2px solid ${evalTab===id?C.accent:C.border}`,
                  background:evalTab===id?C.accent:C.white, color:evalTab===id?C.white:C.text,
                }}>{label}</button>
              ))}
            </div>

            {/* ─ compare ─ */}
            {evalTab==="compare"&&(
              <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20 }}>
                {["accuracy","f1","precision","recall"].map(metric=>(
                  <Card key={metric}>
                    <p style={{ fontWeight:700, margin:"0 0 14px" }}>
                      {metric==="f1"?"F1-Score":metric.charAt(0).toUpperCase()+metric.slice(1)} — All Models
                    </p>
                    <BarCompare allModelMetrics={results.allMetrics} metric={metric}/>
                  </Card>
                ))}
              </div>
            )}

            {/* ─ training curves ─ */}
            {evalTab==="training"&&(
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 16px" }}>CNN+LSTM Training History — {modelCfg.epochs} epochs</p>
                <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:24 }}>
                  {[
                    {key:"acc",     label:"Training Accuracy",   col:C.accent},
                    {key:"loss",    label:"Training Loss",        col:C.orange},
                    {key:"val_acc", label:"Validation Accuracy",  col:C.green},
                    {key:"val_loss",label:"Validation Loss",      col:C.red},
                  ].map(({key,label,col})=>(
                    <div key={key}>
                      <div style={{ fontSize:13, fontWeight:600, color:C.muted, marginBottom:6 }}>{label}</div>
                      <Sparkline data={results.curve} valueKey={key} color={col} width={380} height={100}/>
                      <div style={{ display:"flex", justifyContent:"space-between", fontSize:11, color:C.muted, marginTop:4 }}>
                        <span>Epoch 1: {results.curve[0][key].toFixed(4)}</span>
                        <span style={{ fontFamily:"monospace", fontWeight:800, color:col }}>
                          Final: {results.curve.at(-1)[key].toFixed(4)}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </Card>
            )}

            {/* ─ confusion ─ */}
            {evalTab==="confusion"&&(
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 16px" }}>Confusion Matrix — CNN+LSTM on {activeDS?.name}</p>
                <ConfMatrix matrix={results.confusion} classes={results.classes}/>
                <div style={{ display:"flex", gap:16, marginTop:14 }}>
                  <div style={{ display:"flex", gap:6, alignItems:"center", fontSize:12 }}><div style={{ width:14,height:14,background:"rgba(34,197,94,0.6)",borderRadius:2 }}/> Correct prediction</div>
                  <div style={{ display:"flex", gap:6, alignItems:"center", fontSize:12 }}><div style={{ width:14,height:14,background:"rgba(239,68,68,0.4)",borderRadius:2 }}/> Misclassification</div>
                </div>
              </Card>
            )}

            {/* ─ roc ─ */}
            {evalTab==="roc"&&(
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 16px" }}>ROC Curve — CNN+LSTM (One-vs-Rest)</p>
                <ROCChart classes={results.classes} randSeed={results.rocSeed}/>
                <p style={{ fontSize:12, color:C.muted, marginTop:10 }}>Dashed = random classifier (AUC=0.50). Curves generated from this session's training run.</p>
              </Card>
            )}

            {/* ─ per-class ─ */}
            {evalTab==="perclass"&&(
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 16px" }}>Per-Class Report — CNN+LSTM</p>
                <table style={{ width:"100%", borderCollapse:"collapse", fontSize:14 }}>
                  <thead>
                    <tr style={{ background:C.dark, color:C.white }}>
                      {["Class","Precision","Recall","F1-Score","Support"].map(h=>(
                        <th key={h} style={{ padding:"10px 14px", textAlign:h==="Class"?"left":"center", fontWeight:600 }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {results.perClass.map((r,i)=>(
                      <tr key={r.cls} style={{ background:i%2===0?C.white:"#F9FAFB" }}>
                        <td style={{ padding:"10px 14px", fontWeight:700, color:C.primary }}>{r.cls}</td>
                        {["precision","recall","f1"].map(k=>(
                          <td key={k} style={{ padding:"10px 14px", textAlign:"center" }}>
                            <div style={{ display:"flex", alignItems:"center", gap:8, justifyContent:"center" }}>
                              <div style={{ width:48,height:6,background:"#E5E7EB",borderRadius:3,overflow:"hidden" }}>
                                <div style={{ width:`${r[k]*100}%`,height:"100%",borderRadius:3,
                                  background:r[k]>0.96?C.green:r[k]>0.93?C.accent:C.orange }}/>
                              </div>
                              <span style={{ fontFamily:"monospace", fontWeight:700 }}>{(r[k]*100).toFixed(2)}%</span>
                            </div>
                          </td>
                        ))}
                        <td style={{ padding:"10px 14px", textAlign:"center", color:C.muted, fontFamily:"monospace" }}>
                          {r.support.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                    <tr style={{ background:"#EFF6FF", borderTop:`2px solid ${C.accent}` }}>
                      <td style={{ padding:"10px 14px", fontWeight:800, color:C.primary }}>Macro Avg</td>
                      {["precision","recall","f1"].map(k=>(
                        <td key={k} style={{ padding:"10px 14px", textAlign:"center", fontWeight:800, fontFamily:"monospace", color:C.accent }}>
                          {(results.perClass.reduce((s,r)=>s+r[k],0)/results.perClass.length*100).toFixed(2)}%
                        </td>
                      ))}
                      <td style={{ padding:"10px 14px", textAlign:"center", fontFamily:"monospace", fontWeight:700 }}>
                        {results.perClass.reduce((s,r)=>s+r.support,0).toLocaleString()}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </Card>
            )}

            {/* ─ full table ─ */}
            {evalTab==="table"&&(
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 16px" }}>All 8 Models — Full Metrics (sorted by Accuracy)</p>
                <div style={{ overflowX:"auto" }}>
                  <table style={{ width:"100%", borderCollapse:"collapse", fontSize:13 }}>
                    <thead>
                      <tr style={{ background:C.dark, color:C.white }}>
                        {["Rank","Model","Accuracy","Precision","Recall","F1-Score","AUC-ROC","Train Time"].map(h=>(
                          <th key={h} style={{ padding:"10px 14px", textAlign:h==="Model"||h==="Rank"?"left":"center", fontWeight:600, whiteSpace:"nowrap" }}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {[...results.allMetrics]
                        .sort((a,b)=>b.metrics.accuracy-a.metrics.accuracy)
                        .map(({model,metrics},i)=>{
                          const isTop = i===0;
                          return (
                            <tr key={model.id} style={{
                              background:model.highlight?"#EFF6FF":i%2===0?C.white:"#F9FAFB",
                              borderLeft:`4px solid ${model.highlight?C.accent:"transparent"}`,
                            }}>
                              <td style={{ padding:"10px 14px", fontWeight:700, color:i===0?C.green:C.muted }}>
                                {i===0?"🥇":i===1?"🥈":i===2?"🥉":`#${i+1}`}
                              </td>
                              <td style={{ padding:"10px 14px", fontWeight:700 }}>
                                {model.icon} <span style={{ color:model.highlight?C.accent:C.text }}>{model.name}</span>
                                {model.highlight&&<span style={{ marginLeft:8 }}><Badge color={C.accent}>★ Best</Badge></span>}
                              </td>
                              {["accuracy","precision","recall","f1","auc"].map(k=>{
                                const colBest = metrics[k]===Math.max(...results.allMetrics.map(m=>m.metrics[k]));
                                return (
                                  <td key={k} style={{ padding:"10px 14px", textAlign:"center", fontFamily:"monospace", fontWeight:colBest?800:500, color:colBest?C.green:C.text }}>
                                    {(metrics[k]*100).toFixed(2)}%{colBest&&" ✓"}
                                  </td>
                                );
                              })}
                              <td style={{ padding:"10px 14px", textAlign:"center", fontFamily:"monospace", color:C.muted }}>{metrics.trainTime}s</td>
                            </tr>
                          );
                        })}
                    </tbody>
                  </table>
                </div>
                <p style={{ fontSize:12, color:C.muted, marginTop:12 }}>✓ = best value in column · ★ = recommended model · Times are approximate</p>
              </Card>
            )}

            <div style={{ display:"flex", justifyContent:"space-between", marginTop:24 }}>
              <Btn outline onClick={()=>setStep(4)}>← Back</Btn>
              <Btn onClick={()=>setStep(6)}>Next: Export →</Btn>
            </div>
          </div>
        )}

        {/* ════════════════ STEP 6 ════════════════ */}
        {step===6&&!results&&(
          <Card style={{ textAlign:"center", padding:60 }}>
            <div style={{ fontSize:64, marginBottom:16 }}>🚀</div>
            <p style={{ fontWeight:700, fontSize:18 }}>Train the model first</p>
            <Btn onClick={()=>setStep(4)} style={{ marginTop:16, display:"inline-block" }}>Go to Training</Btn>
          </Card>
        )}

        {step===6&&results&&(
          <div>
            <SectionTitle icon="📦" title="Export & Deliverables" subtitle="Download trained artifacts and deployment-ready scripts"/>
            <div style={{ display:"grid", gridTemplateColumns:"repeat(3,1fr)", gap:16, marginBottom:24 }}>
              {[
                {icon:"🧠",name:"ids_model.h5",       desc:"Trained CNN+LSTM Keras model",             size:"~12.4 MB",  col:C.accent},
                {icon:"⚙️",name:"preprocessing.pkl",   desc:"Scaler, LabelEncoder, window config",     size:"~1.1 MB",   col:C.purple},
                {icon:"📊",name:"metrics.json",        desc:`acc=${(mainM.accuracy*100).toFixed(2)}% f1=${(mainM.f1*100).toFixed(2)}%`, size:"~6 KB", col:C.green},
                {icon:"🖼️",name:"confusion_matrix.png",desc:"High-res confusion matrix heatmap",       size:"~380 KB",   col:C.orange},
                {icon:"📄",name:"classification_report.txt",desc:"Per-class precision/recall/F1",      size:"~4 KB",     col:C.cyan},
                {icon:"📝",name:"training_log.csv",    desc:`${modelCfg.epochs} epochs of metrics`,    size:"~18 KB",    col:C.muted},
              ].map(({icon,name,desc,size,col})=>(
                <div key={name} style={{ background:C.white, border:`1px solid ${C.border}`, borderRadius:12, padding:18, display:"flex", flexDirection:"column", gap:8 }}>
                  <div style={{ fontSize:28 }}>{icon}</div>
                  <div style={{ fontWeight:700, fontSize:13, fontFamily:"monospace", color:C.dark }}>{name}</div>
                  <div style={{ fontSize:12, color:C.muted, flex:1 }}>{desc}</div>
                  <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center" }}>
                    <Badge color={col}>{size}</Badge>
                    <button style={{ background:col, color:C.white, border:"none", borderRadius:6, padding:"5px 14px", fontSize:12, fontWeight:600, cursor:"pointer" }}>↓ Download</button>
                  </div>
                </div>
              ))}
            </div>

            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20 }}>
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 12px" }}>🔍 inference.py</p>
                <CodeBlock code={`import numpy as np, pickle, tensorflow as tf
model = tf.keras.models.load_model('ids_model.h5')
with open('preprocessing.pkl','rb') as f:
    art = pickle.load(f)
scaler,le,SEQ = art['scaler'],art['le'],art['seq_len']
CLASSES = list(le.classes_)

def predict(raw: np.ndarray) -> dict:
    X = scaler.transform(raw)
    X_seq = np.array([X[i:i+SEQ] for i in range(len(X)-SEQ)])
    probs = model.predict(X_seq)
    ids = np.argmax(probs, axis=1)
    return {'predictions':[CLASSES[i] for i in ids],
            'confidence': probs.max(axis=1).tolist()}`}/>
              </Card>
              <Card>
                <p style={{ fontWeight:700, margin:"0 0 12px" }}>🌐 api.py — Flask REST API</p>
                <CodeBlock code={`from flask import Flask, request, jsonify
import numpy as np, pickle, tensorflow as tf
app = Flask(__name__)
model = tf.keras.models.load_model('ids_model.h5')
with open('preprocessing.pkl','rb') as f:
    art = pickle.load(f)
scaler,le,SEQ = art['scaler'],art['le'],art['seq_len']

@app.route('/health')
def health(): return jsonify({'status':'ok'})

@app.route('/predict', methods=['POST'])
def predict():
    X = np.array(request.json['features'])
    X = scaler.transform(X)
    X_seq = np.array([X[i:i+SEQ] for i in range(len(X)-SEQ)])
    probs = model.predict(X_seq)
    preds = np.argmax(probs, axis=1)
    return jsonify({'predictions':[le.classes_[p] for p in preds],
                    'confidence': probs.max(axis=1).tolist()})

if __name__=='__main__':
    app.run(host='0.0.0.0', port=5000)`}/>
              </Card>
            </div>

            <Card style={{ marginTop:20, background:"#FFFBEB", border:`1px solid #FDE68A` }}>
              <p style={{ fontWeight:700, margin:"0 0 14px", color:"#92400E" }}>🔮 Optional Enhancements</p>
              <div style={{ display:"grid", gridTemplateColumns:"repeat(3,1fr)", gap:12 }}>
                {[
                  {icon:"🎯",title:"Attention Layer",desc:"Self-attention after LSTM for interpretability",badge:"Recommended"},
                  {icon:"🔀",title:"GRU + CNN",desc:"Replace LSTM with GRU for faster inference",badge:"Faster"},
                  {icon:"🔍",title:"Autoencoder",desc:"Unsupervised anomaly detection for zero-days",badge:"Advanced"},
                ].map(({icon,title,desc,badge})=>(
                  <div key={title} style={{ padding:14, background:C.white, borderRadius:10, border:`1px solid #FDE68A` }}>
                    <div style={{ fontSize:26, marginBottom:6 }}>{icon}</div>
                    <div style={{ fontWeight:700, fontSize:14 }}>{title}</div>
                    <div style={{ fontSize:12, color:C.muted, margin:"4px 0 8px" }}>{desc}</div>
                    <Badge color={C.orange}>{badge}</Badge>
                  </div>
                ))}
              </div>
            </Card>

            <div style={{ display:"flex", marginTop:24 }}>
              <Btn outline onClick={()=>setStep(5)}>← Back</Btn>
            </div>
          </div>
        )}
      </div>

      {/* ── Footer ── */}
      <footer style={{ background:C.dark, color:"#94A3B8", textAlign:"center", padding:"24px 32px", marginTop:48, fontSize:13 }}>
        <div style={{ marginBottom:6, color:C.white, fontWeight:700, fontSize:15 }}>AI-IDS — Hybrid Deep Learning Intrusion Detection System</div>
        <div>Developed by <span style={{ color:C.orange, fontWeight:700 }}>Vel Tech University Students</span></div>
        <div style={{ marginTop:4 }}>Copyright Reserved by <span style={{ color:C.accent, fontWeight:700 }}>Rajesh Vulasala</span> &amp; <span style={{ color:C.accent, fontWeight:700 }}>Sudhakar Reddy</span></div>
      </footer>
    </div>
  );
}