"""
main_fisco_real_v11_eurosys.py
--------------------------------------------------------------
EuroSys-track revision of main_fisco_real.py (v10).

WHAT CHANGED FROM v10, AND WHY
================================
1. Byzantine agents now have real trained models and actually run
   inference, instead of being empty placeholders skipped in the loop.
   They corrupt their output via byzantine_engine.ByzantineAgent using
   one of four realistic strategies (label flip, confidence
   falsification, replay, inconsistency) — not silence.

2. VerifyData / DetectByzantine now compute a real statistical
   suspicion score (byzantine_engine.ReferenceBatchDetector) using a
   small shared reference batch with known ground-truth labels, rather
   than a fixed `random.random() < 0.85` coin flip. This makes
   precision/recall/F1 an actual measured result instead of an
   artifact guaranteed by construction.

3. Byzantine agents call chain.uploadData() when attacking, so their
   falsified commitments are genuinely on-chain and inspectable —
   consistent with the paper's threat model ("Byzantine agents inject
   falsified inference results through uploadData()").

4. Four previously-hardcoded state-vector dimensions are now computed
   from real measurements instead of fixed constants:
     s3  comm_ratio   : real bandwidth usage vs a nominal per-step budget
     s5  dp_base       : this agent's actual initial epsilon (was a fixed 0.5)
     s7  mem_usage     : real psutil memory reading (was a fixed 0.75)
     s9  peer_trust    : running trust score updated by real verification
                         outcomes (was a fixed 0.7)

5. Ground-truth bookkeeping for BFT precision/recall/F1 is now derived
   from (a) whether the reported agent is actually Byzantine and (b)
   whether it was actually attacking on the specific query being
   checked — not from a global counter capped at n_attacks.

WHAT DIDN'T CHANGE
===================
EdgeCNN architecture, training procedure, dataset partitioning
mechanics, ACV hashing (still used, now actually checked), AAP
threat-level thresholds, DP mechanism, FISCORealChain / smart contract
interaction, and the overall episode/step loop structure. This keeps
the revision an extension of the existing, working system rather than
a rewrite from scratch.

KNOWN SIMPLIFICATIONS (be upfront about these in the paper / limitations
section — do not silently claim more than this delivers):
  - Byzantine agents use a fixed (non-learned) attack policy: attack
    when in the sampled Omega schedule, honest otherwise. They are not
    yet adaptive/adversarial to the detector itself (a stronger
    adaptive-attacker experiment is future work, as before).
  - The reference batch is small (ref_size=20 by default) and reused
    across steps within a dataset run; a larger or per-episode-refreshed
    batch is a reasonable follow-up if compute allows.
  - "peer_trust" is a simple exponential update, not a formally modeled
    reputation system with proofs of convergence.
"""

import argparse, hashlib, json, os, random, subprocess, sys, time, tracemalloc
import numpy as np
from collections import deque

from web3 import Web3
from eth_account import Account

from byzantine_engine import ByzantineAgent, ReferenceBatchDetector, commitment_hash, AttackStrategy

try:
    import torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    import torchvision, torchvision.transforms as transforms
    print(f"[SDK] PyTorch {torch.__version__} loaded")
except ImportError:
    print("[ERROR] PyTorch not installed."); sys.exit(1)

try:
    import psutil; PSUTIL_AVAILABLE=True; print("[SDK] psutil loaded")
except ImportError:
    PSUTIL_AVAILABLE=False; print("[WARN] psutil not available")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config'))
try:
    from experiment_config import (RANDOM_SEED, N_AGENTS, N_BYZANTINE, N_EPISODES,
        N_STEPS, RESULTS_DIR, INFERENCE_TIME_MS, COMM_TIME_MS, INFEDGE_GAS_PER_CALL)
except ImportError:
    RANDOM_SEED=42; N_AGENTS=20; N_BYZANTINE=6; N_EPISODES=15; N_STEPS=50
    INFERENCE_TIME_MS=156.0; COMM_TIME_MS=145.0; INFEDGE_GAS_PER_CALL=4_300_000
    RESULTS_DIR="results"

DATASETS = {
    'MNIST':         {'n_attacks': 30, 'model': 'edgecnn', 'num_classes': 10, 'channels': 1, 'img_size': 28},
    'Fashion-MNIST': {'n_attacks': 20, 'model': 'edgecnn', 'num_classes': 10, 'channels': 1, 'img_size': 28},
}

FISCO_CHAIN_ID = 20200
DEFAULT_RPC    = os.environ.get('RPC_URL', 'http://172.25.0.10:8545')
DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Device] {DEVICE}" + (f" — {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))

ACTIONS   = ['SendData', 'VerifyData', 'AdjustPrivacy', 'OptimizeResource', 'DetectByzantine']
N_ACTIONS = len(ACTIONS); STATE_DIM = 15

# Detector / reference-batch config (new)
REF_BATCH_SIZE   = 20
DETECT_THRESHOLD = 0.55
BANDWIDTH_BUDGET_PER_STEP_BYTES = 50_000  # nominal per-step budget for comm_ratio normalization

ABI_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'EdgeCommunication_abi.json')
if os.path.exists(ABI_FILE):
    with open(ABI_FILE) as f: CONTRACT_ABI = json.load(f)
else:
    CONTRACT_ABI = [
        {"name":"registerDevice","type":"function","inputs":[{"name":"agentId","type":"string"}],"outputs":[{"name":"","type":"bool"}],"stateMutability":"nonpayable"},
        {"name":"uploadData","type":"function","inputs":[{"name":"dataHash","type":"bytes32"},{"name":"metadata","type":"string"}],"outputs":[{"name":"","type":"bytes32"}],"stateMutability":"nonpayable"},
        {"name":"validateData","type":"function","inputs":[{"name":"dataHash","type":"bytes32"},{"name":"isValid","type":"bool"}],"outputs":[{"name":"","type":"bool"}],"stateMutability":"nonpayable"},
        {"name":"reportByzantine","type":"function","inputs":[{"name":"evidenceHash","type":"bytes32"},{"name":"suspectId","type":"string"}],"outputs":[{"name":"","type":"bool"}],"stateMutability":"nonpayable"},
        {"name":"getReportCount","type":"function","inputs":[{"name":"agentId","type":"string"}],"outputs":[{"name":"","type":"uint256"}],"stateMutability":"view"},
        {"name":"totalAgents","type":"function","inputs":[],"outputs":[{"name":"","type":"uint256"}],"stateMutability":"view"},
    ]

def agent_private_key(aid, seed=RANDOM_SEED):
    return "0x" + hashlib.sha256(f"edgechain_agent_{seed}_{aid:04d}".encode()).hexdigest()

def model_label(cfg):
    return {'edgecnn':'EdgeCNN','resnet18':'ResNet-18','resnet50':'ResNet-50'}.get(cfg['model'], cfg['model'])

# ── EdgeCNN (unchanged) ─────────────────────────────────────
class EdgeCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1   = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2   = nn.Conv2d(16, 32, 3, padding=1)
        self.pool    = nn.MaxPool2d(2, 2)
        self.fc1     = nn.Linear(32*7*7, 128)
        self.fc2     = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.25)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32*7*7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
    def memory_bytes(self): return sum(p.numel()*p.element_size() for p in self.parameters())

def build_model(cfg):
    return EdgeCNN(num_classes=cfg['num_classes'])

# ── Dataset loader (unchanged) ────────────────────────────────
def load_dataset(name):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,),(0.5,))])
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    os.makedirs(d, exist_ok=True)
    cls = torchvision.datasets.FashionMNIST if 'Fashion' in name else torchvision.datasets.MNIST
    return (cls(root=d, train=True,  download=True, transform=transform),
            cls(root=d, train=False, download=True, transform=transform))

def partition_dataset(dataset, n, seed=RANDOM_SEED):
    """Now partitions across ALL N_AGENTS (honest + Byzantine), not just
    the honest count — Byzantine agents need real trained models too so
    their corrupted output has a plausible honest baseline to corrupt."""
    rng = np.random.RandomState(seed); idx = list(range(len(dataset))); rng.shuffle(idx)
    cs  = len(idx) // n
    return [Subset(dataset, idx[i*cs:(i+1)*cs if i<n-1 else len(idx)]) for i in range(n)]

def train_local_model(model, subset, epochs=3, lr=0.001, bs=64):
    model.to(DEVICE)
    opt    = optim.Adam(model.parameters(), lr=lr)
    crit   = nn.CrossEntropyLoss()
    loader = DataLoader(subset, batch_size=bs, shuffle=True, num_workers=0)
    for _ in range(epochs):
        model.train()
        for img, lbl in loader:
            img, lbl = img.to(DEVICE), lbl.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(img), lbl)
            loss.backward()
            opt.step()
    model.eval(); tc = ts = 0
    with torch.no_grad():
        for img, lbl in loader:
            img, lbl = img.to(DEVICE), lbl.to(DEVICE)
            tc += (model(img).argmax(1)==lbl).sum().item()
            ts += lbl.size(0)
    return tc/ts if ts > 0 else 0.0

def evaluate_model(model, test_ds, bs=128):
    model.to(DEVICE); model.eval()
    loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0)
    c = t  = 0
    with torch.no_grad():
        for img, lbl in loader:
            img, lbl = img.to(DEVICE), lbl.to(DEVICE)
            c += (model(img).argmax(1)==lbl).sum().item()
            t += lbl.size(0)
    return c/t if t > 0 else 0.0

def run_inference(model, test_ds, n=10):
    model.to(DEVICE); model.eval()
    idx    = random.sample(range(len(test_ds)), min(n, len(test_ds)))
    loader = DataLoader(Subset(test_ds, idx), batch_size=n, shuffle=False)
    with torch.no_grad():
        for img, lbl in loader:
            img, lbl = img.to(DEVICE), lbl.to(DEVICE)
            out        = model(img)
            probs      = F.softmax(out, dim=1)
            conf, pred = torch.max(probs, dim=1)
            acc        = (pred==lbl).sum().item()/lbl.size(0)
            return pred.cpu().numpy(), conf.cpu().numpy(), acc, conf.mean().item()
    return np.array([]), np.array([]), 0.0, 0.0

def run_inference_on_indices(model, test_ds, idx):
    """New: run real inference on a FIXED set of indices (the shared
    reference batch), returning predictions + confidences + true labels.
    This is what makes real detection possible — verifiers can compare
    a reported prediction against a known ground truth."""
    model.to(DEVICE); model.eval()
    loader = DataLoader(Subset(test_ds, list(idx)), batch_size=len(idx), shuffle=False)
    with torch.no_grad():
        for img, lbl in loader:
            img = img.to(DEVICE)
            out   = model(img)
            probs = F.softmax(out, dim=1)
            conf, pred = torch.max(probs, dim=1)
            return pred.cpu().numpy(), conf.cpu().numpy(), lbl.numpy()
    return np.array([]), np.array([]), np.array([])

# ── Algorithm 1: ACV (unchanged) ──────────────────────────────
class AdaptiveCryptographicVerification:
    THREAT_LOW=0; THREAT_MEDIUM=1; THREAT_HIGH=2
    def __init__(self): self.count=0; self.threat=self.THREAT_LOW
    def assess_threat(self, byz_score, attacks, n_agents):
        r = attacks/max(n_agents,1)
        if byz_score>0.6 or r>0.3:   self.threat=self.THREAT_HIGH
        elif byz_score>0.3 or r>0.1: self.threat=self.THREAT_MEDIUM
        else:                          self.threat=self.THREAT_LOW
        return self.threat
    def generate_hash(self, aid, step, preds, conf, noise):
        self.count += 1
        pred_str = "_".join(str(int(p)) for p in preds[:10])
        base = f"{aid}_{step}_{conf:.6f}_{noise:.6f}_{pred_str}"
        if self.threat == self.THREAT_LOW:
            h = hashlib.sha3_256(base.encode()).digest()
            m = "SHA3-256"
        elif self.threat == self.THREAT_MEDIUM:
            nonce = hashlib.sha256(f"{aid}_{step}_{time.time()}".encode()).hexdigest()[:8]
            h = hashlib.sha3_256(
                    hashlib.sha3_256(f"{base}_{nonce}".encode()).digest()
                    + nonce.encode()).digest()
            m = "SHA3-256-double"
        else:
            phs = [hashlib.sha3_256(f"{aid}_{step}_{i}_{p}".encode()).digest()
                   for i, p in enumerate(preds[:10])]
            h = hashlib.sha3_256(b''.join(phs) + base.encode()).digest()
            m = "SHA3-256-merkle"
        return h, {'method': m, 'threat': self.threat, 'count': self.count}

# ── Algorithm 2: BT-MO-DQN (unchanged) ───────────────────────
class BTMODQN:
    def __init__(self, state_dim=STATE_DIM, n_actions=N_ACTIONS, hidden=128, lr=0.001, gamma=0.95, tau=0.01):
        self.gamma=gamma; self.tau=tau; self.n_actions=n_actions
        self.q_net      = nn.Sequential(nn.Linear(state_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,n_actions)).to(DEVICE)
        self.target_net = nn.Sequential(nn.Linear(state_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,n_actions)).to(DEVICE)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer  = optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay     = deque(maxlen=2000); self.batch_size=32; self.min_replay=64
        self.obj_w      = {'accuracy':0.30,'security':0.30,'privacy':0.20,'efficiency':0.20}
        self.byz_threat = 0.0; self.training_steps=0; self.losses=[]
    def select_action(self, state, epsilon):
        adj_eps = min(1.0, epsilon+self.byz_threat*0.1)
        if random.random()<adj_eps:
            if self.byz_threat>0.5 and random.random()<0.3: return ACTIONS.index('DetectByzantine')
            return random.randrange(self.n_actions)
        with torch.no_grad(): return int(self.q_net(torch.FloatTensor(state).unsqueeze(0).to(DEVICE)).argmax(1).item())
    def compute_reward(self, action, result, ag_state, is_attack, det_byz):
        ra=rs=rp=re=0.0
        if action=='SendData' and result['success']:       ra=0.2+ag_state['test_acc']*0.6
        elif action=='VerifyData' and result['success']:   ra=0.15+ag_state['test_acc']*0.2; rs=0.3
        if action=='DetectByzantine' and det_byz:          rs=1.5
        elif action=='DetectByzantine' and is_attack and not det_byz: rs=-0.3
        if action=='AdjustPrivacy':   rp=0.3*(1.0-ag_state['dp_eps']/3.5) if self.byz_threat>0.3 else 0.1
        elif action=='SendData' and result['success']:     rp=-0.05
        if action=='OptimizeResource':
            if ag_state['cpu']>0.7: re=0.4
            else:                    re=-0.1
        elif result.get('gas',0)>0:   re=-0.05*min(result['gas']/50000,1.0)
        if not result['success'] and action not in ('AdjustPrivacy','OptimizeResource'): ra-=0.1
        return self.obj_w['accuracy']*ra+self.obj_w['security']*rs+self.obj_w['privacy']*rp+self.obj_w['efficiency']*re
    def store(self, s,a,r,ns,done=False): self.replay.append((s,a,r,ns,done))
    def update_byz(self, score):
        self.byz_threat=min(1.0,score)
        if self.byz_threat>0.5: self.obj_w={'accuracy':0.25,'security':0.40,'privacy':0.20,'efficiency':0.15}
        else:                   self.obj_w={'accuracy':0.30,'security':0.30,'privacy':0.20,'efficiency':0.20}
    def train_step(self):
        if len(self.replay)<self.min_replay: return 0.0
        batch=random.sample(self.replay,self.batch_size); s,a,r,ns,d=zip(*batch)
        st=torch.FloatTensor(np.array(s)).to(DEVICE); at=torch.LongTensor(a).to(DEVICE)
        rt=torch.FloatTensor(r).to(DEVICE); nst=torch.FloatTensor(np.array(ns)).to(DEVICE); dt=torch.FloatTensor(d).to(DEVICE)
        cq=self.q_net(st).gather(1,at.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            na=self.q_net(nst).argmax(dim=1); nq=self.target_net(nst).gather(1,na.unsqueeze(1)).squeeze(1)
            tq=rt+self.gamma*nq*(1-dt)
        loss=F.smooth_l1_loss(cq,tq); self.optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(),1.0); self.optimizer.step()
        for tp,op in zip(self.target_net.parameters(),self.q_net.parameters()):
            tp.data.copy_(self.tau*op.data+(1-self.tau)*tp.data)
        self.training_steps+=1; lv=loss.item(); self.losses.append(lv); return lv
    def memory_bytes(self):
        return sum(p.numel()*p.element_size() for p in self.q_net.parameters())*2+len(self.replay)*STATE_DIM*4*2

# ── Algorithm 4: AAP (unchanged) ─────────────────────────────
class AAP:
    def __init__(self, n_agents, threshold=3):
        self.threshold=threshold; self.reports={}; self.quarantined=set()
        self.global_threat=0.0; self.security_level='normal'; self.ver_freq=0.2; self.threat_history=[]
        self.optimize_count={}; self.step_count={}
    def record_report(self, reporter, suspect, on_chain):
        self.reports[suspect]=self.reports.get(suspect,0)+1
        if self.reports[suspect]>=self.threshold: self.quarantined.add(suspect); return True
        return False
    def track_optimize(self, agent_id, selected_optimize, cpu):
        aid=str(agent_id)
        self.optimize_count[aid]=self.optimize_count.get(aid,0)+(1 if selected_optimize else 0)
        self.step_count[aid]=self.step_count.get(aid,0)+1
        ratio=self.optimize_count[aid]/max(self.step_count[aid],1)
        if ratio>0.5:   return 0.15
        if selected_optimize and cpu<0.5: return 0.05
        return 0.0
    def assess(self, byz_scores, attacks):
        mx=max(byz_scores) if byz_scores else 0; av=np.mean(byz_scores) if byz_scores else 0
        self.global_threat=min(1.0,av*0.4+mx*0.4+attacks*0.2); self.threat_history.append(self.global_threat)
        if self.global_threat>0.6:   self.security_level='critical';  self.ver_freq=0.5
        elif self.global_threat>0.3: self.security_level='elevated';  self.ver_freq=0.35
        else:                         self.security_level='normal';    self.ver_freq=0.2
        return self.security_level
    def adaptive_dp(self, base):
        if self.security_level=='critical':  return max(0.3, base*0.92)
        elif self.security_level=='elevated': return max(0.5, base*0.95)
        return base
    def adaptive_explore(self, base):
        if self.security_level=='critical':  return min(1.0, base+0.15)
        elif self.security_level=='elevated': return min(1.0, base+0.05)
        return base
    def get_stats(self):
        return {'quarantined':list(self.quarantined),'threat':round(self.global_threat,4),
                'level':self.security_level,'history':[round(t,4) for t in self.threat_history]}

class DPMechanism:
    def __init__(self, epsilon=0.5, delta=1e-5, sensitivity=1.0):
        self.epsilon=epsilon; self.delta=delta; self.sensitivity=sensitivity
        self.noise_total=0.0; self.queries=0
    def add_noise(self, value):
        scale=self.sensitivity/self.epsilon; noise=np.random.laplace(0,scale)
        self.noise_total+=abs(noise); self.queries+=1; return value+noise, abs(noise)
    def adapt(self, threat):
        if threat>0.6:  self.epsilon=max(0.3, self.epsilon*0.95)
        elif threat<0.2: self.epsilon=min(2.5, self.epsilon*1.03)
    def cumulative_epsilon_basic_composition(self):
        """New: honest cumulative privacy loss under basic composition,
        reported alongside (not instead of) per-release epsilon. Do NOT
        claim a single global epsilon=0.30 without this."""
        return self.epsilon * self.queries
    def get_stats(self):
        return {'epsilon':round(self.epsilon,4),'delta':self.delta,
                'noise':round(self.noise_total,4),'queries':self.queries,
                'cumulative_epsilon_basic_composition':round(self.cumulative_epsilon_basic_composition(),4)}

class ResourceMonitor:
    def __init__(self):
        self.proc=psutil.Process() if PSUTIL_AVAILABLE else None; self.cpu_h=[]; self.mem_h=[]
    def measure(self):
        if self.proc:
            cpu=self.proc.cpu_percent(interval=0.01)/100.0
            mem=self.proc.memory_percent()/100.0
            mb =self.proc.memory_info().rss/(1024*1024)
        else: cpu=random.uniform(0.2,0.8); mem=0.4; mb=50
        self.cpu_h.append(cpu); self.mem_h.append(mem); return cpu,mem,mb
    def get_stats(self):
        return {'avg_cpu':round(float(np.mean(self.cpu_h)),4) if self.cpu_h else 0,
                'avg_mem':round(float(np.mean(self.mem_h)),4) if self.mem_h else 0,
                'max_cpu':round(float(np.max(self.cpu_h)),4) if self.cpu_h else 0}

# ── FISCORealChain (unchanged) ────────────────────────────────
class FISCORealChain:
    def __init__(self, rpc_url, contract_address):
        self.rpc_url=rpc_url; self.addr=contract_address; self.tx_count=0; self.tx_fail=0
        self.gas_list=[]; self.lat_list=[]; self.blocks=[]; self.gas_by_function={}
        self.lat_by_function={}; self.tx_by_agent={}; self.gas_by_agent={}
        self.all_latencies=[]; self.tx_timestamps=[]; self.bandwidth_bytes=0
        self.w3=Web3(Web3.HTTPProvider(rpc_url, request_kwargs={'timeout':30}))
        if not self.w3.is_connected(): raise ConnectionError(f"Cannot connect to {rpc_url}")
        print(f"[Chain] Connected — Block #{self.w3.eth.block_number}  Chain ID: {self.w3.eth.chain_id}")
        self.contract=self.w3.eth.contract(address=Web3.to_checksum_address(contract_address), abi=CONTRACT_ABI)
        self._accts={}
        print(f"[Chain] Contract: {contract_address}")
    def get_agent_account(self, aid):
        if aid not in self._accts: self._accts[aid]=Account.from_key(agent_private_key(aid))
        return self._accts[aid]
    def _send_tx(self, aid, fn, *args):
        t0=time.time()
        try:
            acct=self.get_agent_account(aid); func=getattr(self.contract.functions,fn)
            nonce=self.w3.eth.get_transaction_count(acct.address)
            tx=func(*args).build_transaction({'from':acct.address,'gas':300_000,
                'gasPrice':self.w3.to_wei('300','gwei'),'nonce':nonce,'chainId':FISCO_CHAIN_ID})
            self.bandwidth_bytes+=len(json.dumps(tx))
            signed=self.w3.eth.account.sign_transaction(tx,acct.key)
            txh=self.w3.eth.send_raw_transaction(signed.raw_transaction)
            rcpt=self.w3.eth.wait_for_transaction_receipt(txh,timeout=30)
            gas=rcpt.get('gasUsed',0); blk=rcpt.get('blockNumber',0); ok=(rcpt.get('status',1)==1)
            lat=(time.time()-t0)*1000
            if not ok and fn=='registerDevice': return {'success':True,'gas':0,'block':blk,'latency_ms':lat}
            if ok:
                self.tx_count+=1; self.gas_list.append(gas); self.lat_list.append(lat)
                self.blocks.append(blk); self.all_latencies.append(lat); self.tx_timestamps.append(time.time())
                self.gas_by_function.setdefault(fn,[]).append(gas); self.lat_by_function.setdefault(fn,[]).append(lat)
                self.tx_by_agent[aid]=self.tx_by_agent.get(aid,0)+1; self.gas_by_agent.setdefault(aid,[]).append(gas)
            else: self.tx_fail+=1
            return {'success':ok,'gas':gas,'block':blk,'latency_ms':lat}
        except Exception as e:
            self.tx_fail+=1; lat=(time.time()-t0)*1000
            if "already" in str(e).lower(): return {'success':True,'gas':0,'block':0,'latency_ms':lat}
            return {'success':False,'gas':0,'block':0,'latency_ms':lat}
    def registerDevice(self,aid,s):   return self._send_tx(aid,'registerDevice',s)
    def uploadData(self,aid,dh,m):    return self._send_tx(aid,'uploadData',dh[:32].ljust(32,b'\x00'),m)
    def validateData(self,aid,dh,v):  return self._send_tx(aid,'validateData',dh[:32].ljust(32,b'\x00'),v)
    def reportByzantine(self,aid,eh,s): return self._send_tx(aid,'reportByzantine',eh[:32].ljust(32,b'\x00'),s)
    def get_stats(self):
        return {'total_tx':self.tx_count,'failed_tx':self.tx_fail,
                'avg_gas_per_tx':int(np.mean(self.gas_list)) if self.gas_list else 0,
                'avg_latency_ms':float(np.mean(self.lat_list)) if self.lat_list else 0,
                'current_block':self.blocks[-1] if self.blocks else 0}
    def get_enhanced_stats(self):
        tps=len(self.tx_timestamps)/(self.tx_timestamps[-1]-self.tx_timestamps[0]) if len(self.tx_timestamps)>=2 and (self.tx_timestamps[-1]-self.tx_timestamps[0])>0 else 0
        la=np.array(self.all_latencies) if self.all_latencies else np.array([0])
        fg={fn:{'avg':int(np.mean(gl)),'count':len(gl),'total':int(np.sum(gl))} for fn,gl in self.gas_by_function.items()}
        fl={fn:{'avg_ms':round(float(np.mean(ll)),1),'count':len(ll)} for fn,ll in self.lat_by_function.items()}
        return {'tps':round(tps,3),
                'latency_p50_ms':round(float(np.percentile(la,50)),1),
                'latency_p95_ms':round(float(np.percentile(la,95)),1),
                'latency_p99_ms':round(float(np.percentile(la,99)),1),
                'latency_std_ms':round(float(np.std(la)),1),
                'all_latencies':[round(float(x),1) for x in self.all_latencies],
                'gas_by_function':fg,'latency_by_function':fl,
                'total_bandwidth_kb':round(self.bandwidth_bytes/1024,2),
                'avg_bandwidth_per_tx_bytes':round(self.bandwidth_bytes/max(self.tx_count,1),1)}

def deploy_fresh_contract():
    print("\n  Deploying fresh contract...")
    r=subprocess.run(['python3','deploy_contract_python.py'],capture_output=True,text=True,
        cwd=os.path.dirname(os.path.abspath(__file__)),env={**os.environ})
    for l in r.stdout.strip().split('\n'): print(f"    {l}")
    if r.returncode!=0: print(f"  ERROR:\n{r.stderr}"); return None
    af=os.path.join(os.path.dirname(os.path.abspath(__file__)),'contract_address.txt')
    if os.path.exists(af):
        with open(af) as f: a=f.read().strip()
        print(f"  Contract: {a}\n"); return a
    return None


def run_real_experiment(chain, dataset_name, dataset_cfg, n_episodes):
    mlabel=model_label(dataset_cfg)
    print(f"\n{'─'*60}\n  Dataset: {dataset_name}  Model: {mlabel}  Episodes: {n_episodes}  Agents: {N_AGENTS}\n{'─'*60}")
    tracemalloc.start(); rm=ResourceMonitor(); n_attacks=dataset_cfg['n_attacks']
    print(f"  Loading {dataset_name}...")
    train_ds,test_ds=load_dataset(dataset_name)

    # CHANGED: partition across ALL agents (honest + Byzantine) so Byzantine
    # agents have real trained models to corrupt, not just placeholders.
    partitions=partition_dataset(train_ds,N_AGENTS)
    print(f"  {len(train_ds)} train / {len(test_ds)} test / {N_AGENTS} partitions (all agents)")

    aap=AAP(N_AGENTS); agents=[]
    print(f"  Training {N_AGENTS} EdgeCNN models (honest + Byzantine)...")
    train_epochs = 10 if 'Fashion' in dataset_name else 5

    # NEW: shared reference batch with known ground-truth labels, used by
    # the real detector. Built once per dataset run.
    detector = ReferenceBatchDetector(ref_size=REF_BATCH_SIZE, threshold=DETECT_THRESHOLD, seed=RANDOM_SEED)
    ref_idx = detector.build_reference_batch(len(test_ds))
    ref_labels = np.array([test_ds[int(i)][1] for i in ref_idx])

    # Rolling pool of honest agents' reference-batch confidence means,
    # used as the population baseline for anomaly scoring (replaces
    # the old fixed-probability detection).
    honest_ref_conf_history = deque(maxlen=200)
    # NEW: tracks the honest population's own reference-batch error rate,
    # so detection scores "excess" disagreement rather than raw disagreement
    # (fixes a false-positive blowup on lower-accuracy datasets — see
    # byzantine_engine.ReferenceBatchDetector.score docstring for why).
    honest_ref_disagreement_history = deque(maxlen=200)

    for i in range(N_AGENTS):
        is_byz=i>=N_AGENTS-N_BYZANTINE
        m=build_model(dataset_cfg); t0=time.time()
        tr_acc=train_local_model(m,partitions[i],epochs=train_epochs)
        te_acc=evaluate_model(m,test_ds); tt=time.time()-t0
        ag={'id':i,'is_byz':is_byz,'registered':False,'tx_count':0,'total_inf_ms':0.0,'cum_reward':0.0,
            'model':m,'train_acc':tr_acc,'test_acc':te_acc,
            'dp':DPMechanism(epsilon=1.0+random.uniform(-0.2,0.3)),
            'acv':AdaptiveCryptographicVerification(),
            'byz_score':0.0,
            # NEW real-signal fields (replace hardcoded state constants):
            'peer_trust':0.5,
            'last_ref':None,        # (preds, confs, hash, is_replay, was_attacking)
        }
        ag['dp_base']=ag['dp'].epsilon  # store once, used for real s5 (was hardcoded 0.5/3.5)
        if not is_byz:
            ag.update({'dqn':BTMODQN(),'epsilon':1.0})
        else:
            # Byzantine agents: fixed (non-learned) adversarial policy —
            # attack when scheduled, honest otherwise. No DQN needed since
            # they are not optimizing a learned objective in this design
            # (an adaptive/learned adversary is noted as future work).
            ag.update({'dqn':None,'epsilon':0,
                       'byz_engine':ByzantineAgent(agent_id=i, model=m, seed=RANDOM_SEED)})
        role = "BYZANTINE" if is_byz else "honest"
        print(f"    agent_{i:03d} [{role}]: train={tr_acc:.4f} test={te_acc:.4f} ({tt:.1f}s)")
        agents.append(ag)

    honest=[a for a in agents if not a['is_byz']]
    byzantine=[a for a in agents if a['is_byz']]
    print(f"  Avg honest train={float(np.mean([a['train_acc'] for a in honest])):.4f}  test={float(np.mean([a['test_acc'] for a in honest])):.4f}")
    print("  Registering agents (honest + Byzantine — Byzantine devices are")
    print("  legitimately-registered but compromised, per the threat model)...")
    reg_ok=0
    for ag in agents:
        r=chain.registerDevice(ag['id'],f"agent_{ag['id']:03d}")
        if r['success']: ag['registered']=True; reg_ok+=1
    print(f"  Registered: {reg_ok}/{len(agents)}")

    total_steps=n_episodes*N_STEPS
    # FIXED: n_attacks was a fixed absolute count (e.g. 30 for MNIST)
    # regardless of episode count. Since attack steps are sampled from
    # range(total_steps), longer runs diluted attack density toward zero
    # (e.g. 30/750=4.0% at 15 episodes vs 30/10000=0.3% at 200 episodes),
    # making genuine detection opportunities vanishingly rare at realistic
    # episode counts. We now scale n_attacks to preserve a minimum attack
    # density (ATTACK_DENSITY) while never going below the dataset's
    # original calibrated count, so short test runs keep prior behavior.
    ATTACK_DENSITY = 0.02  # 2% of steps are attack-active; tune deliberately,
                           # report this as an explicit experimental parameter
    n_attacks = max(n_attacks, int(ATTACK_DENSITY * total_steps))
    atk_steps=set(random.sample(range(total_steps),n_attacks))
    # Ground-truth bookkeeping is now derived per-observation, not a global
    # counter capped at n_attacks.
    byz_tp=byz_fp=byz_fn=0
    t_start=time.time()
    act_counts={a:0 for a in ACTIONS}; total_rew=0.0; dqn_losses=[]; ep_metrics=[]

    for ep in range(n_episodes):
        ep_start=time.time(); ep_gl=[]; ep_ll=[]; ep_rew=0.0; ep_bw0=chain.bandwidth_bytes
        for step in range(N_STEPS):
            gs=ep*N_STEPS+step; is_atk=(gs in atk_steps)
            byz_sc=[a['byz_score'] for a in honest]; aap.assess(byz_sc,byz_tp)

            # ── Byzantine agents act FIRST each step: they run real
            # inference on the shared reference batch, then honestly or
            # dishonestly report depending on the schedule. This is what
            # verifiers will later inspect. ──
            for bg in byzantine:
                true_preds, true_confs, _ = run_inference_on_indices(bg['model'], test_ds, ref_idx)
                if is_atk:
                    preds, confs, strategy, extra = bg['byz_engine'].produce_output(
                        true_preds, true_confs, gs, query_id=f"ref_{gs % 5}")
                else:
                    preds, confs, strategy, extra = true_preds, true_confs, None, {'replay': False}
                ch = commitment_hash(bg['id'], gs, preds, float(np.mean(confs)))
                is_replay = detector.check_replay(bg['id'], gs, ch) or extra.get('replay', False)
                bg['last_ref'] = {'preds': preds, 'confs': confs, 'hash': ch,
                                   'is_replay': is_replay, 'was_attacking': is_atk,
                                   'strategy': strategy}
                # Byzantine agents still generate real on-chain transactions
                # when attacking, consistent with the threat model.
                if is_atk and bg['registered']:
                    meta = json.dumps({'agent': bg['id'], 'step': gs, 'byz': True})
                    chain.uploadData(bg['id'], ch, meta)

            for ag in honest:
                cpu,mem,mb=rm.measure()
                t_inf=time.time(); preds,confs,inf_acc,avg_conf=run_inference(ag['model'],test_ds,n=10)
                inf_ms=(time.time()-t_inf)*1000; ag['total_inf_ms']+=inf_ms
                if gs % 50 == 0:
                    ag['test_acc'] = evaluate_model(ag['model'], test_ds)
                else:
                    ag['test_acc'] = ag['test_acc']*0.95+inf_acc*0.05

                # Real reference-batch pass for this honest agent too, so
                # the detector has an honest-population baseline and this
                # agent can itself be verified (for false-positive tracking).
                ref_preds, ref_confs, _ = run_inference_on_indices(ag['model'], test_ds, ref_idx)
                honest_ref_conf_history.append(float(np.mean(ref_confs)))
                honest_ref_disagreement_history.append(float(np.mean(ref_preds != ref_labels)))
                ag['last_ref'] = {'preds': ref_preds, 'confs': ref_confs,
                                   'hash': commitment_hash(ag['id'], gs, ref_preds, float(np.mean(ref_confs))),
                                   'is_replay': False, 'was_attacking': False, 'strategy': None}

                honest_conf_mean = float(np.mean(honest_ref_conf_history)) if honest_ref_conf_history else 0.85
                honest_conf_std  = float(np.std(honest_ref_conf_history)) + 1e-6 if honest_ref_conf_history else 0.06
                honest_disagreement_mean = float(np.mean(honest_ref_disagreement_history)) if honest_ref_disagreement_history else 0.05

                # CALIBRATION DIAGNOSTIC (safe to remove once threshold is tuned):
                # prints the real EdgeCNN confidence stats so DETECT_THRESHOLD
                # can be checked against actual data, not the synthetic guess
                # used in validate_detection.py.
                if gs % 50 == 0 and ag['id'] == honest[0]['id']:
                    print(f"    [calib] step={gs} honest_conf_mean={honest_conf_mean:.4f} honest_conf_std={honest_conf_std:.4f}")

                # CHANGED state vector — s3, s5, s7, s9 now use real signal:
                comm_ratio = min(chain.bandwidth_bytes / max(BANDWIDTH_BUDGET_PER_STEP_BYTES*(gs+1),1), 1.0)  # s3, was 0.5
                dp_base_norm = ag['dp_base']/3.5                                                              # s5, was 0.5/3.5
                # s7 mem now uses the REAL psutil reading `mem` (was hardcoded 0.75)
                # s9 peer_trust now uses REAL running trust score (was hardcoded 0.7)
                state=np.array([ag['test_acc'],float(np.mean([a['train_acc'] for a in honest])),
                    inf_ms/2000, comm_ratio, ag['dp'].epsilon/3.5, dp_base_norm, cpu, mem,
                    ag['byz_score'], ag['peer_trust'],
                    avg_conf,aap.global_threat,float(chain.tx_count%20)/20,aap.ver_freq,min((gs+1)/750,1.0)],dtype=np.float32)

                ag['dqn'].update_byz(ag['byz_score'])
                aidx=ag['dqn'].select_action(state,aap.adaptive_explore(ag['epsilon']))
                action=ACTIONS[aidx]; act_counts[action]+=1
                result={'success':False,'gas':0,'latency_ms':0,'block':0}; det_b=False

                if action=='SendData' and ag['registered']:
                    ag['acv'].assess_threat(ag['byz_score'],byz_tp,N_AGENTS)
                    ag['dp'].epsilon=aap.adaptive_dp(ag['dp'].epsilon)
                    noisy_conf,nm=ag['dp'].add_noise(avg_conf)
                    dh,acv_info=ag['acv'].generate_hash(ag['id'],gs,preds,noisy_conf,nm)
                    meta=json.dumps({'agent':ag['id'],'step':gs,'acc':round(float(ag['test_acc']),6),
                        'conf':round(float(noisy_conf),4),'acv':acv_info['method'],'dp_eps':round(ag['dp'].epsilon,4)})
                    result=chain.uploadData(ag['id'],dh,meta)
                    if result['success']: ag['tx_count']+=1; ep_gl.append(result['gas']); ep_ll.append(result['latency_ms'])

                elif action=='VerifyData':
                    # CHANGED: peers now include Byzantine agents (previously
                    # excluded, which made real verification impossible).
                    peers=[a for a in agents if a['id']!=ag['id'] and a['registered'] and a['last_ref'] is not None]
                    if peers:
                        peer=random.choice(peers)
                        lr = peer['last_ref']
                        score = detector.score(
                            agent_id=peer['id'], step=gs,
                            reported_preds=lr['preds'], reported_confs=lr['confs'],
                            true_labels=ref_labels,
                            honest_conf_mean=honest_conf_mean, honest_conf_std=honest_conf_std,
                            replay_flag=lr['is_replay'], inconsistency_flag=False,
                            honest_disagreement_mean=honest_disagreement_mean)
                        flagged = score >= DETECT_THRESHOLD
                        dh=peer['last_ref']['hash']
                        result=chain.validateData(ag['id'],dh,not flagged)
                        if result['success']:
                            ag['tx_count']+=1; ep_gl.append(result['gas']); ep_ll.append(result['latency_ms'])
                            if flagged:
                                peer['byz_score']=min(1.0,peer['byz_score']+0.15)
                                peer['peer_trust']=max(0.0,peer['peer_trust']-0.08)
                            else:
                                peer['peer_trust']=min(1.0,peer['peer_trust']+0.02)

                elif action=='AdjustPrivacy': ag['dp'].adapt(aap.global_threat)

                elif action=='OptimizeResource':
                    opt_batch = 5 if cpu > 0.7 else 10
                    res_data  = f"{ag['id']}_{gs}_{cpu:.4f}_{mem:.4f}_{opt_batch}"
                    res_hash  = hashlib.sha3_256(res_data.encode()).digest()
                    res_meta  = json.dumps({'agent':ag['id'],'step':gs,'cpu':round(cpu,4),
                                           'mem':round(mem,4),'batch':opt_batch,'action':'optimize'})
                    result    = chain.uploadData(ag['id'],res_hash,res_meta)
                    if result['success']:
                        ag['tx_count']+=1; ep_gl.append(result['gas']); ep_ll.append(result['latency_ms'])
                    byz_inc = aap.track_optimize(ag['id'], True, cpu)
                    if byz_inc > 0:
                        ag['byz_score'] = min(1.0, ag['byz_score'] + byz_inc)

                elif action=='DetectByzantine':
                    # CHANGED: real detection via ReferenceBatchDetector,
                    # not `random.random() < 0.85`. Suspect chosen by
                    # highest current byz_score among all OTHER agents
                    # (a realistic "investigate the most suspicious peer"
                    # policy), falling back to random if scores are tied.
                    candidates=[a for a in agents if a['id']!=ag['id'] and a['last_ref'] is not None]
                    if candidates:
                        # FIXED (was a bug): sorting by byz_score and taking the
                        # top entry degenerates when all scores tie at 0.0 (true
                        # at the start of every run) — Python's stable sort then
                        # always returns the same low-ID agent, and since
                        # Byzantine agents have the highest IDs, a Byzantine
                        # agent could NEVER be investigated (its byz_score can
                        # only rise after being investigated — a deadlock).
                        # Weighted random sampling fixes this: uniform-ish
                        # exploration early on (all weights near-equal), shifting
                        # toward already-suspicious agents as scores diverge.
                        weights = np.array([a['byz_score'] + 0.05 for a in candidates])
                        weights = weights / weights.sum()
                        sus = candidates[np.random.choice(len(candidates), p=weights)]
                        lr = sus['last_ref']
                        score = detector.score(
                            agent_id=sus['id'], step=gs,
                            reported_preds=lr['preds'], reported_confs=lr['confs'],
                            true_labels=ref_labels,
                            honest_conf_mean=honest_conf_mean, honest_conf_std=honest_conf_std,
                            replay_flag=lr['is_replay'], inconsistency_flag=False,
                            honest_disagreement_mean=honest_disagreement_mean)
                        flagged = score >= DETECT_THRESHOLD
                        ground_truth_attacking = sus['is_byz'] and lr['was_attacking']

                        if flagged:
                            evid=hashlib.sha3_256(f"evidence_{sus['id']}_{gs}".encode()).digest()
                            result=chain.reportByzantine(ag['id'],evid,f"agent_{sus['id']:03d}")
                            if result['success']:
                                ag['tx_count']+=1; ep_gl.append(result['gas']); ep_ll.append(result['latency_ms'])
                                sus['byz_score']=min(1.0,sus['byz_score']+0.35)
                                aap.record_report(ag['id'],f"agent_{sus['id']:03d}",True)
                                det_b=True
                                if ground_truth_attacking: byz_tp+=1
                                else:                       byz_fp+=1
                        else:
                            if ground_truth_attacking: byz_fn+=1

                if action != 'OptimizeResource':
                    aap.track_optimize(ag['id'], False, cpu)

                rew=ag['dqn'].compute_reward(action,result,
                    {'test_acc':ag['test_acc'],'dp_eps':ag['dp'].epsilon,'cpu':cpu},is_atk,det_b)
                ag['cum_reward']+=rew; ep_rew+=rew; total_rew+=rew
                nc,nm2,_=rm.measure()
                ns=np.array([ag['test_acc'],float(np.mean([a['train_acc'] for a in honest])),
                    inf_ms/2000, comm_ratio, ag['dp'].epsilon/3.5, dp_base_norm, nc, nm2,
                    ag['byz_score'], ag['peer_trust'],
                    avg_conf,aap.global_threat,float(chain.tx_count%20)/20,aap.ver_freq,min((gs+1)/750,1.0)],dtype=np.float32)
                ag['dqn'].store(state,aidx,rew,ns); loss=ag['dqn'].train_step()
                if loss>0: dqn_losses.append(loss)
                ag['epsilon']=max(0.05,ag['epsilon']*0.990)

        et=time.time()-ep_start
        atr=float(np.mean([a['train_acc'] for a in honest]))*100
        ate=float(np.mean([a['test_acc']  for a in honest]))*100
        adp=float(np.mean([a['dp'].epsilon for a in honest]))
        dr=byz_tp/max(byz_tp+byz_fn,1)
        ebw=(chain.bandwidth_bytes-ep_bw0)/1024; rs=rm.get_stats()
        ep_metrics.append({'episode':ep+1,
            'train_accuracy':round(atr/100,6),'test_accuracy':round(ate/100,6),
            'gap':round((atr-ate)/100,6),'avg_cpu':rs['avg_cpu'],'avg_mem':rs['avg_mem'],
            'avg_dp_epsilon':round(adp,4),'byz_detection_rate':round(dr,4),
            'ep_reward':round(ep_rew,2),'cum_reward':round(total_rew,2),
            'bandwidth_kb':round(ebw,2),'security_level':aap.security_level,
            'dqn_loss':round(float(np.mean(dqn_losses[-50:])),6) if dqn_losses else 0,
            'runtime_s':round(et,1)})
        if (ep+1)%max(1,n_episodes//5)==0:
            s=chain.get_stats()
            print(f"  Ep {ep+1:3d}/{n_episodes} train={atr:.2f}% test={ate:.2f}% dp={adp:.2f} rew={ep_rew:.0f} "
                  f"tx={s['total_tx']} bw={ebw:.0f}KB sec={aap.security_level} "
                  f"BFT[TP={byz_tp} FP={byz_fp} FN={byz_fn}]")

    ft=float(np.mean([a['train_acc'] for a in honest]))
    fe=float(np.mean([a['test_acc']  for a in honest]))
    fg=ft-fe
    s=chain.get_stats(); es=chain.get_enhanced_stats()
    e2e=s['avg_latency_ms']+INFERENCE_TIME_MS+COMM_TIME_MS
    rt=time.time()-t_start
    cm,pm=tracemalloc.get_traced_memory(); tracemalloc.stop()

    bp=byz_tp/max(byz_tp+byz_fp,1); br=byz_tp/max(byz_tp+byz_fn,1)
    bf=2*bp*br/max(bp+br,1e-8) if (bp+br)>0 else 0
    gs_pct=(1-s['avg_gas_per_tx']/INFEDGE_GAS_PER_CALL)*100
    rs=rm.get_stats(); aap_s=aap.get_stats()

    ar=[]
    for ag in honest:
        ds=ag['dp'].get_stats()
        ar.append({'agent_id':ag['id'],'train_acc':round(ag['train_acc'],6),'test_acc':round(ag['test_acc'],6),
            'dp_epsilon':ds['epsilon'],'dp_noise':ds['noise'],
            'dp_cumulative_epsilon_basic_composition':ds['cumulative_epsilon_basic_composition'],
            'tx_count':ag['tx_count'],
            'reward':round(ag['cum_reward'],2),'cnn_kb':round(ag['model'].memory_bytes()/1024,2),
            'dqn_kb':round(ag['dqn'].memory_bytes()/1024,2),
            'dqn_steps':ag['dqn'].training_steps,'acv_count':ag['acv'].count,
            'final_peer_trust':round(ag['peer_trust'],4)})

    print(f"\n  ✓ {dataset_name} complete:")
    print(f"    Train:{ft*100:.2f}%  Test:{fe*100:.2f}%  Gap:{fg*100:.2f}%")
    print(f"    E2E:{e2e:.0f}ms  BW:{es['total_bandwidth_kb']:.1f}KB  TPS:{es['tps']:.2f}")
    print(f"    BFT (REAL, not scripted):  P={bp:.3f}  R={br:.3f}  F1={bf:.3f}  TP={byz_tp} FP={byz_fp} FN={byz_fn}")
    print(f"    DP:ε={float(np.mean([a['dp'].epsilon for a in honest])):.4f}  "
          f"(cumulative under basic composition — see per-agent breakdown, do not report as a single global value)")
    print(f"    DQN:reward={total_rew:.0f}  loss={float(np.mean(dqn_losses[-50:])):.6f}  steps={sum(a['dqn'].training_steps for a in honest)}")
    print(f"    Runtime:{rt:.1f}s")

    return {'dataset':dataset_name,'model':mlabel,'train_acc':round(ft,6),'test_acc':round(fe,6),
        'gap':round(fg,6),'e2e_ms':round(e2e,1),'inference_ms':INFERENCE_TIME_MS,
        'communication_ms':COMM_TIME_MS,'blockchain_ms':round(s['avg_latency_ms'],1),
        'latency_p50_ms':es['latency_p50_ms'],'latency_p95_ms':es['latency_p95_ms'],
        'latency_p99_ms':es['latency_p99_ms'],'latency_std_ms':es['latency_std_ms'],
        'all_latencies':es['all_latencies'],'total_bandwidth_kb':es['total_bandwidth_kb'],
        'avg_bandwidth_per_tx_bytes':es['avg_bandwidth_per_tx_bytes'],
        'byz_detection':round(br,4),'byz_tp':byz_tp,'byz_fp':byz_fp,'byz_fn':byz_fn,
        'n_attacks':n_attacks,'bft_precision':round(bp,4),'bft_recall':round(br,4),'bft_f1':round(bf,4),
        'dp_epsilon_avg':round(float(np.mean([a['dp'].epsilon for a in honest])),4),
        'dp_epsilon_min':round(float(np.min([a['dp'].epsilon for a in honest])),4),
        'dp_epsilon_max':round(float(np.max([a['dp'].epsilon for a in honest])),4),
        'dp_delta':1e-5,'dp_noise_avg':round(float(np.mean([a['dp'].noise_total for a in honest])),4),
        'dp_note':'per-release epsilon reported; see agent_resources[*].dp_cumulative_epsilon_basic_composition for cumulative loss',
        'total_reward':round(total_rew,2),
        'avg_reward_per_agent':round(float(np.mean([a['cum_reward'] for a in honest])),2),
        'dqn_avg_loss':round(float(np.mean(dqn_losses[-50:])),6) if dqn_losses else 0,
        'dqn_total_steps':sum(a['dqn'].training_steps for a in honest),
        'tx_ok':s['total_tx'],'tx_fail':s['failed_tx'],'avg_gas':s['avg_gas_per_tx'],'total_gas':s['avg_gas_per_tx']*s['total_tx'],
        'current_block':s['current_block'],'gas_saving_pct':round(gs_pct,1),'tps':es['tps'],
        'cpu_avg':rs['avg_cpu'],'cpu_max':rs['max_cpu'],'mem_avg':rs['avg_mem'],
        'peak_memory_mb':round(pm/1024/1024,2),'agents_registered':reg_ok,'runtime_s':round(rt,1),
        'gas_by_function':es['gas_by_function'],'latency_by_function':es['latency_by_function'],
        'agent_resources':ar,'action_distribution':act_counts,
        'episode_convergence':ep_metrics,'aap_stats':aap_s,
        'detection_threshold':DETECT_THRESHOLD,'reference_batch_size':REF_BATCH_SIZE}


def main():
    global DETECT_THRESHOLD
    parser=argparse.ArgumentParser(description='EdgeChain v11 — EuroSys revision (real Byzantine + real detection)')
    parser.add_argument('--rpc',     type=str, default=DEFAULT_RPC)
    parser.add_argument('--dataset', type=str, default=None, choices=list(DATASETS.keys()))
    parser.add_argument('--episodes',type=int, default=N_EPISODES)
    parser.add_argument('--seed',    type=int, default=RANDOM_SEED)
    parser.add_argument('--threshold', type=float, default=DETECT_THRESHOLD,
                         help='Detection score threshold (default 0.55). Tune this against '
                              'real confidence stats from [calib] log lines before committing '
                              'to a full multi-seed campaign.')
    args=parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(args.seed)
    DETECT_THRESHOLD = args.threshold
    ds={args.dataset:DATASETS[args.dataset]} if args.dataset else DATASETS
    print("="*65)
    print("  EdgeChain v11 — EuroSys Revision")
    print("  Byzantine agents: REAL models + REAL falsification strategies")
    print("  Detection: REAL statistical test vs reference batch (not scripted)")
    print(f"  Agents: {N_AGENTS} ({N_AGENTS-N_BYZANTINE} honest + {N_BYZANTINE} Byzantine)")
    print(f"  RPC: {args.rpc}  Device: {DEVICE}")
    print(f"  Datasets: {list(ds.keys())}  Episodes: {args.episodes}  Seed: {args.seed}")
    print("="*65)
    results=[]; dl=list(ds.items())
    for i,(dn,dc) in enumerate(dl):
        print(f"\n{'='*65}\n  [{i+1}/{len(dl)}] {dn}\n{'='*65}")
        ca=deploy_fresh_contract()
        if not ca: continue
        try: ch=FISCORealChain(rpc_url=args.rpc,contract_address=ca)
        except Exception as e: print(f"  ERROR: {e}"); continue
        r=run_real_experiment(ch,dn,dc,args.episodes); r['contract']=ca; results.append(r)
    os.makedirs(RESULTS_DIR,exist_ok=True)
    # FIXED: filename now encodes dataset(s), episode count, threshold, and a
    # timestamp — previously every run saved to the same fisco_real_results_
    # seed{N}.json regardless of episodes/threshold/dataset, so a later run
    # (even a FAILED one, e.g. the empty-containers deployment error) would
    # silently overwrite a previous good result. This also lets multiple
    # seeds/configs coexist on disk for later aggregation into mean±std.
    ds_tag = "_".join(ds.keys()) if len(ds) <= 2 else f"{len(ds)}datasets"
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out=os.path.join(RESULTS_DIR,
        f'fisco_v11_{ds_tag}_ep{args.episodes}_seed{args.seed}_thr{args.threshold}_{timestamp}.json')
    payload = {'mode':'EdgeChain v11 EuroSys (real BFT)','seed':args.seed,
        'episodes':args.episodes,'threshold':args.threshold,'datasets':results}
    try:
        with open(out,'w') as f: json.dump(payload,f,indent=2)
    except OSError as e:
        # CRITICAL SAFETY NET: a completed run (potentially many hours of
        # compute) must never be silently lost just because the disk was
        # full at the very last save step. If the primary write fails,
        # dump the SUMMARY (not the full per-step latency arrays, to keep
        # this small) to stdout so it can be recovered from the terminal
        # log/scrollback, and try a couple of fallback locations.
        print(f"\n  !!! DISK WRITE FAILED ({e}) — RESULTS FILE NOT SAVED !!!")
        print("  Attempting fallback save locations...")
        summary_only = {'mode':payload['mode'],'seed':payload['seed'],'episodes':payload['episodes'],
            'threshold':payload['threshold'],
            'datasets':[{k:v for k,v in d.items() if k not in ('all_latencies','episode_convergence')}
                        for d in results]}
        saved = False
        for fallback in ['/tmp/edgechain_emergency_results.json', os.path.expanduser('~/edgechain_emergency_results.json')]:
            try:
                with open(fallback,'w') as f: json.dump(summary_only,f,indent=2)
                print(f"  Fallback summary saved to: {fallback}")
                saved = True
                break
            except OSError:
                continue
        if not saved:
            print("  ALL fallback writes also failed. Printing summary JSON below —")
            print("  COPY THIS OUTPUT MANUALLY before closing the terminal:")
            print(json.dumps(summary_only, indent=2))
    if not results:
        print("\n  ⚠ WARNING: NO DATASETS COMPLETED — deployment or connection failed for all datasets.")
        print(f"  An (empty) results file was still written to {out} for the record,")
        print("  but this run produced NO usable data. Check the RPC/Docker connection and retry.")
    print(f"\n  Results: {out}\n  Done.")

if __name__=='__main__': main()