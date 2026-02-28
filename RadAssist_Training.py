# ============================================================================
# RadAssist — COMPLETE Colab Notebook (ALL cells, ready to copy-paste)
# ============================================================================
#
# This file contains ALL cells for the entire training pipeline.
#
# WHAT THE MODEL DOES:
#   Input:  "Findings: 15mm nodule in the right upper lobe, stable..."
#   Output: [{"variable":"lesion_type","value":"nodule"},
#            {"variable":"lesion_size_mm","value":"15"}, ...]
#
# ============================================================================


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 1 — Install dependencies                                             ║
# ║  ⚠️ MUST restart runtime after this cell (Runtime → Restart runtime)       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# STEP 1: Remove vllm (already on Colab, broken, conflicts with everything)
!pip uninstall vllm -y 2>/dev/null || true

# STEP 2: Install unsloth and its deps WITHOUT pulling vllm back
!pip install --no-deps unsloth unsloth_zoo

# STEP 3: Install all the deps we actually need
!pip install -q xformers trl peft accelerate bitsandbytes datasets
!pip install -q sentencepiece protobuf huggingface_hub tokenizers
!pip install -q kagglehub[pandas-datasets] google-genai gguf

print("="*60)
print("CELL 1 ✅ — Dependencies installed")
print("⚠️  NOW: Runtime → Restart runtime, then run Cell 2")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 2 — Import unsloth FIRST + Mount Drive + Gemini                      ║
# ║  ⚠️ Run this AFTER restarting runtime                                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# Import unsloth BEFORE anything else (their requirement)
import unsloth
print(f"✅ Unsloth: {unsloth.__version__}")

from google.colab import drive
drive.mount("/content/drive")

import os, time, json, ast, traceback
DRIVE_SAVE_DIR = "/content/drive/MyDrive/RadAssist"
os.makedirs(DRIVE_SAVE_DIR, exist_ok=True)
print(f"✅ Drive mounted → {DRIVE_SAVE_DIR}")

# ──── Gemini ────
from google import genai

GEMINI_API_KEY = "AIzaSyCgUG01A-vY_uspk3k9tMvydAAq8IXRvv0"
client = genai.Client(api_key=GEMINI_API_KEY)

GEMINI_MODEL = None
for model_name in ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3-flash"]:
    try:
        test = client.models.generate_content(model=model_name, contents="Say OK")
        GEMINI_MODEL = model_name
        print(f"✅ Gemini: {model_name} → {test.text.strip()}")
        break
    except Exception as e:
        print(f"  ⚠️ {model_name}: {str(e)[:80]}")

if not GEMINI_MODEL:
    print("❌ No Gemini model available! Check key or quota.")

print("="*60)
print("CELL 2 ✅ — Unsloth + Drive + Gemini ready")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 3 — Download data & extract ONLY reports (cached on Drive)            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import pandas as pd

REPORTS_CSV = os.path.join(DRIVE_SAVE_DIR, "reports_clean.csv")

if os.path.exists(REPORTS_CSV):
    print(f"⚡ Loading cached reports from Drive...")
    reports_df = pd.read_csv(REPORTS_CSV)
    print(f"✅ Loaded {len(reports_df)} reports from cache")
else:
    print("📥 First run — downloading from Kaggle...")

    os.environ["KAGGLE_USERNAME"] = "cyprienoudart"
    os.environ["KAGGLE_KEY"] = "KGAT_0fe1f248f368e5fee5345bbef9bbe40a"

    import kagglehub
    handle = "simhadrisadaram/mimic-cxr-dataset"
    path = kagglehub.dataset_download(handle)
    print(f"✅ Downloaded to: {path}")
    print(f"   Files: {os.listdir(path)}")

    # Find the CSV
    csv_path = os.path.join(path, "mimic_cxr_aug_train.csv")
    if not os.path.exists(csv_path):
        for root, dirs, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    csv_path = os.path.join(root, f)
                    print(f"   Found: {csv_path}")
                    break

    df = pd.read_csv(csv_path)
    print(f"✅ Raw data: {df.shape[0]} rows, columns: {list(df.columns)}")

    # Extract ONLY reports
    def parse_report(text_cell):
        if pd.isna(text_cell):
            return None
        try:
            parsed = ast.literal_eval(str(text_cell))
            if isinstance(parsed, list) and len(parsed) > 0:
                return " ".join(str(t).strip() for t in parsed if t)
            return None
        except (ValueError, SyntaxError):
            if isinstance(text_cell, str) and len(text_cell) > 20:
                return text_cell.strip()
            return None

    # Try 'text' column, fallback to first string column
    text_col = "text" if "text" in df.columns else None
    if not text_col:
        for c in df.columns:
            if df[c].dtype == "object" and df[c].str.len().mean() > 100:
                text_col = c
                break
    print(f"   Using column: '{text_col}'")

    df["report"] = df[text_col].apply(parse_report)
    reports_df = df[["report"]].dropna(subset=["report"])
    reports_df = reports_df[reports_df["report"].str.len() > 50].reset_index(drop=True)

    reports_df.to_csv(REPORTS_CSV, index=False)
    print(f"💾 Saved {len(reports_df)} reports to Drive ({os.path.getsize(REPORTS_CSV)/1e6:.1f} MB)")

print(f"\n📊 {len(reports_df)} reports")
print(f"   Min: {reports_df['report'].str.len().min()}, "
      f"Median: {reports_df['report'].str.len().median():.0f}, "
      f"Max: {reports_df['report'].str.len().max()}")
print(f"\n📝 Sample:\n   {reports_df.iloc[0]['report'][:300]}...")

print("="*60)
print("CELL 3 ✅ — Reports loaded")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 4 — Load Mistral 7B + LoRA                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import torch

print(f"🖥️  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE ❌'}")
if torch.cuda.is_available():
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"   Used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/mistral-7b-bnb-4bit",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# Set Mistral Instruct chat template (base model doesn't have one, TRL needs it)
tokenizer.chat_template = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "[INST] {{ message['content'] }} [/INST]"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] }}{{ eos_token }}"
    "{% endif %}"
    "{% endfor %}"
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"✅ Mistral 7B loaded + chat template set")

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"✅ LoRA — trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
print(f"📊 GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB")

print("="*60)
print("CELL 4 ✅ — Model ready")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 5 — Prompt template + Reward function                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

SYSTEM_PROMPT = """You are a radiology report parser specialized in pulmonary oncology.

Given a chest X-ray radiology report, extract ALL clinically relevant findings as a JSON array of (variable, value) pairs.

Rules:
1. Output ONLY valid JSON — no text before or after
2. Each entry: {"variable": "...", "value": "..."}
3. Variable names must be precise clinical terms
4. Values must be faithfully extracted — NEVER hallucinate
5. Capture ALL findings: lesions, effusions, cardiac, mediastinal, osseous, devices
6. Include temporal comparisons if mentioned

Example:
[
  {"variable": "lesion_type", "value": "nodule"},
  {"variable": "lesion_location", "value": "right upper lobe"},
  {"variable": "lesion_size_mm", "value": "15"},
  {"variable": "pleural_effusion", "value": "absent"},
  {"variable": "cardiac_silhouette", "value": "normal"},
  {"variable": "change_vs_prior", "value": "unchanged"}
]"""

def format_prompt(report_text):
    return f"<s>[INST] {SYSTEM_PROMPT}\n\nExtract all findings from this radiology report:\n\n{report_text} [/INST]"

# ──── Gemini reward ────
JUDGE_PROMPT = """Score this radiology report extraction 0-10 on each criterion.

ORIGINAL REPORT:
{report}

MODEL OUTPUT:
{model_output}

Criteria:
- format_compliance (0.15): Valid JSON, correct [{{variable, value}}] structure
- completeness (0.30): All important findings captured
- variable_adequacy (0.20): Variable names are precise and clinical
- value_accuracy (0.25): Values faithfully extracted, no hallucination
- no_redundancy (0.10): No duplicate entries

RESPOND ONLY WITH JSON:
{{"format_compliance": X, "completeness": X, "variable_adequacy": X, "value_accuracy": X, "no_redundancy": X}}"""

WEIGHTS = {"format_compliance":0.15, "completeness":0.30, "variable_adequacy":0.20,
           "value_accuracy":0.25, "no_redundancy":0.10}

def compute_reward(report, model_output, retries=2):
    """Score with Gemini. Falls back to format-based score if API fails."""
    # Quick format check (used as fallback)
    format_score = 0.0
    try:
        parsed = json.loads(model_output)
        if isinstance(parsed, list) and all(
            isinstance(x, dict) and "variable" in x and "value" in x for x in parsed
        ):
            format_score = 0.3 + min(len(parsed) * 0.02, 0.2)  # Bonus for more entries
    except Exception:
        format_score = 0.0

    for attempt in range(retries + 1):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=JUDGE_PROMPT.format(report=report[:1500], model_output=model_output[:1500])
            )
            text = resp.text.strip()
            # Clean markdown code blocks
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
            scores = json.loads(text)
            reward = sum(scores.get(k, 0) * w for k, w in WEIGHTS.items()) / 10.0
            return min(max(reward, 0.0), 1.0)
        except Exception as e:
            wait = (attempt + 1) * 5
            if attempt < retries:
                time.sleep(wait)
            else:
                return format_score

# ──── Test ────
good = compute_reward(
    "Findings: 15mm nodule in right upper lobe. No effusion.",
    json.dumps([{"variable":"lesion_type","value":"nodule"},{"variable":"lesion_size_mm","value":"15"},
                {"variable":"lesion_location","value":"right upper lobe"},{"variable":"pleural_effusion","value":"absent"}])
)
bad = compute_reward("Findings: 15mm nodule.", "I see a nodule")
print(f"✅ Reward — good: {good:.3f}, bad: {bad:.3f} → {'✅ discriminative' if good > bad else '⚠️ check Gemini'}")

print("="*60)
print("CELL 5 ✅ — Prompt + reward ready")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 6 — Build dataset (10 reports for test)                               ║
# ║  ⚠️  Change NUM_REPORTS to 1000 for full training later                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

from datasets import Dataset

NUM_REPORTS = 10  # ← Change to 1000 for full training

sample_df = reports_df.sample(n=min(NUM_REPORTS, len(reports_df)), random_state=42).reset_index(drop=True)

# GRPOTrainer expects a "prompt" column with chat-format messages
train_data = []
for _, row in sample_df.iterrows():
    train_data.append({
        "prompt": [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nExtract all findings from this radiology report:\n\n{row['report']}"}],
    })
train_dataset = Dataset.from_list(train_data)

print(f"✅ Dataset: {len(train_dataset)} reports")
for i in range(min(3, len(train_data))):
    content = train_data[i]["prompt"][0]["content"]
    print(f"   [{i}] {content[-120:]}...")

print("="*60)
print("CELL 6 ✅ — Dataset ready")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 7 — GRPO Training                                                    ║
# ║  ⏱️  ~2 min per report. 10 reports ≈ 20 min                                 ║
# ║  💾 Checkpoints auto-save to Google Drive                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

from trl import GRPOConfig, GRPOTrainer

CHECKPOINT_DIR = os.path.join(DRIVE_SAVE_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# The reward function MUST accept these keyword args (TRL 2026 API)
def reward_function(prompts, completions, **kwargs):
    """
    Args:
        prompts: list of prompt strings
        completions: list of completion strings
    Returns:
        list of float rewards
    """
    rewards = []
    for i in range(len(completions)):
        completion_text = completions[i]
        if isinstance(completion_text, list):
            # Chat format: [{"role":"assistant","content":"..."}]
            completion_text = completion_text[-1].get("content", str(completion_text))
        elif isinstance(completion_text, dict):
            completion_text = completion_text.get("content", str(completion_text))
        else:
            completion_text = str(completion_text)

        # Extract the report from the prompt
        prompt_text = prompts[i]
        if isinstance(prompt_text, list):
            prompt_text = prompt_text[-1].get("content", str(prompt_text))
        elif isinstance(prompt_text, dict):
            prompt_text = prompt_text.get("content", str(prompt_text))
        else:
            prompt_text = str(prompt_text)

        # Get just the report text
        report = prompt_text
        if "Extract all findings from this radiology report:" in report:
            report = report.split("Extract all findings from this radiology report:")[-1].strip()

        reward = compute_reward(report, completion_text)
        rewards.append(float(reward))
        print(f"  🏆 [{i}] reward={reward:.3f} | {completion_text[:60].replace(chr(10),' ')}...")
    return rewards

grpo_config = GRPOConfig(
    output_dir=CHECKPOINT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=5e-6,
    max_completion_length=512,   # Reduced for T4 memory
    num_generations=2,           # Reduced for T4 memory (was 3)
    logging_steps=1,
    save_steps=10,
    report_to="none",
    remove_unused_columns=False,
    bf16=False,                  # T4 doesn't support bf16
    fp16=True,                   # Use fp16 instead
)

trainer = GRPOTrainer(
    model=model,
    args=grpo_config,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    reward_funcs=reward_function,
)

print(f"🚀 Training — {NUM_REPORTS} reports × 2 generations")
print(f"💾 Checkpoints → {CHECKPOINT_DIR}")
print(f"⏱️  ~{NUM_REPORTS * 2} minutes")
print("="*60)

t0 = time.time()
try:
    result = trainer.train()
    elapsed = (time.time() - t0) / 60
    print(f"\n🎉 Done in {elapsed:.1f}min — loss: {result.training_loss:.4f}")
except KeyboardInterrupt:
    print(f"\n⏹️ Stopped after {(time.time()-t0)/60:.1f}min — checkpoints on Drive ✅")
except Exception as e:
    print(f"\n❌ Error after {(time.time()-t0)/60:.1f}min: {e}")
    print(traceback.format_exc())
    print(f"\n💡 Common fixes:")
    print(f"   • OOM → Reduce max_completion_length or num_generations")
    print(f"   • Gemini 429 → Wait 30s and re-run")
    print(f"   • Checkpoints saved to: {CHECKPOINT_DIR}")
    raise

print("="*60)
print("CELL 7 ✅ — Training done")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 8 — PREVIEW: See what the model outputs on real reports               ║
# ║  🔍 Run this AFTER the test training (Cell 7) to see real examples          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

FastLanguageModel.for_inference(model)
preview_df = reports_df.sample(n=5, random_state=42)

print("🔍 MODEL OUTPUT PREVIEW — Real reports")
print("   NOTE: MIMIC-CXR reports are in ENGLISH.")
print("   The model outputs in the same language as the input.\n")

for idx, (_, row) in enumerate(preview_df.iterrows()):
    report = row["report"]
    inputs = tokenizer(format_prompt(report), return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=512, temperature=0.1,
            do_sample=True, pad_token_id=tokenizer.eos_token_id
        )
    generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    print(f"\n{'═'*60}")
    print(f"📝 REPORT {idx+1}")
    print(f"{'─'*60}")
    print(f"{report[:400]}{'...' if len(report) > 400 else ''}")
    print(f"\n🤖 MODEL OUTPUT:")
    print(f"{'─'*60}")

    try:
        parsed = json.loads(generated)
        print(f"✅ Valid JSON — {len(parsed)} entries\n")
        max_var = max((len(e.get('variable','')) for e in parsed), default=10)
        print(f"  {'VARIABLE'.ljust(max_var)}  │  VALUE")
        print(f"  {'─'*max_var}──┼──{'─'*30}")
        for e in parsed:
            v = e.get('variable', '?')
            print(f"  {v.ljust(max_var)}  │  {e.get('value', '?')}")
    except Exception:
        print(f"❌ Raw (not valid JSON):\n   {generated[:500]}")

    r = compute_reward(report, generated)
    print(f"\n  🏆 Reward: {r:.3f}")

print(f"\n{'═'*60}")
print("CELL 8 ✅ — Preview done")
print("If outputs look good → Cell 9 (full training) → Cell 10 (export)")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 9 — FULL TRAINING (8 hours, all reports)                              ║
# ║  💾 Saves to Google Drive every ~20 minutes (every 5 steps)                 ║
# ║  ⚠️ Change NUM_REPORTS_FULL below if needed                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

from trl import GRPOConfig, GRPOTrainer
from datasets import Dataset

NUM_REPORTS_FULL = 1000       # ← Adjust: all reports for full training
SAVE_EVERY_N_STEPS = 5       # ≈ every 20 min on T4

CHECKPOINT_DIR_FULL = os.path.join(DRIVE_SAVE_DIR, "checkpoints_full")
os.makedirs(CHECKPOINT_DIR_FULL, exist_ok=True)

# Build full dataset
FastLanguageModel.for_training(model)
full_df = reports_df.sample(n=min(NUM_REPORTS_FULL, len(reports_df)), random_state=0).reset_index(drop=True)
full_train_data = []
for _, row in full_df.iterrows():
    full_train_data.append({
        "prompt": [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nExtract all findings from this radiology report:\n\n{row['report']}"}],
    })
full_dataset = Dataset.from_list(full_train_data)
print(f"✅ Full dataset: {len(full_dataset)} reports")

grpo_config_full = GRPOConfig(
    output_dir=CHECKPOINT_DIR_FULL,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=5e-6,
    max_completion_length=512,
    num_generations=2,
    logging_steps=1,
    save_steps=SAVE_EVERY_N_STEPS,
    save_total_limit=10,        # Keep last 10 checkpoints
    report_to="none",
    remove_unused_columns=False,
    bf16=False,
    fp16=True,
)

trainer_full = GRPOTrainer(
    model=model,
    args=grpo_config_full,
    tokenizer=tokenizer,
    train_dataset=full_dataset,
    reward_funcs=reward_function,
)

total_steps = len(full_dataset) // 4  # batch_size * grad_accum = 4
print(f"🚀 FULL TRAINING")
print(f"   Reports: {len(full_dataset)} | Steps: ~{total_steps}")
print(f"   💾 Saving every {SAVE_EVERY_N_STEPS} steps (~{SAVE_EVERY_N_STEPS*4} min)")
print(f"   📁 {CHECKPOINT_DIR_FULL}")
print("="*60)

t0 = time.time()
try:
    result = trainer_full.train()
    print(f"\n🎉 DONE in {(time.time()-t0)/60:.1f}min — loss: {result.training_loss:.4f}")
except KeyboardInterrupt:
    print(f"\n⏹️ Stopped after {(time.time()-t0)/60:.1f}min — checkpoints on Drive ✅")
except Exception as e:
    print(f"\n❌ Error after {(time.time()-t0)/60:.1f}min: {e}")
    print(traceback.format_exc())
    print(f"💡 Checkpoints safe on Drive: {CHECKPOINT_DIR_FULL}")

print("="*60)
print("CELL 9 ✅ — Full training done")
print("="*60)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 10 — Export GGUF + Modelfile → Google Drive                           ║
# ║  📥 Then download to your Mac and use with Ollama                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

EXPORT_DIR = os.path.join(DRIVE_SAVE_DIR, "export")
os.makedirs(EXPORT_DIR, exist_ok=True)
print("📦 Exporting...")

try:
    print("[1/3] Merging LoRA...")
    model.save_pretrained_merged(EXPORT_DIR, tokenizer, save_method="merged_16bit")
    print("✅ Merged")
except Exception as e:
    print(f"⚠️ Merge failed ({e}), saving adapter only...")
    model.save_pretrained(EXPORT_DIR)
    tokenizer.save_pretrained(EXPORT_DIR)

try:
    print("[2/3] Converting to GGUF...")
    model.save_pretrained_gguf(EXPORT_DIR, tokenizer, quantization_method="q4_k_m")
    print("✅ GGUF exported")
except Exception as e:
    print(f"⚠️ GGUF error: {e}")

gguf_files = [f for f in os.listdir(EXPORT_DIR) if f.endswith(".gguf")]
gguf_name = gguf_files[0] if gguf_files else "model.gguf"
gguf_path = os.path.join(EXPORT_DIR, gguf_name)
gguf_size = os.path.getsize(gguf_path) / 1e9 if os.path.exists(gguf_path) else 0

modelfile_content = f"""FROM ./{gguf_name}
PARAMETER temperature 0.1
PARAMETER num_ctx 2048
SYSTEM \"\"\"You are a radiology report parser specialized in pulmonary oncology.
Extract ALL clinically relevant findings as a JSON array: [{{"variable":"...","value":"..."}}].
Output ONLY valid JSON.\"\"\"
"""
with open(os.path.join(EXPORT_DIR, "Modelfile"), "w") as f:
    f.write(modelfile_content)

print(f"""
{'='*60}
✅ EXPORT COMPLETE — {gguf_name} ({gguf_size:.1f} GB)
{'='*60}

� HOW TO USE ON YOUR MAC:

  1. Download from Google Drive → MyDrive/RadAssist/export/
     • {gguf_name}
     • Modelfile

  2. Put both files in:
     ~/Documents/work/personal/Hackathon/RadAssist/model/

  3. Create the Ollama model:
     cd ~/Documents/work/personal/Hackathon/RadAssist/model/
     ollama create radassist -f Modelfile

  4. Run it interactively:
     ollama run radassist

  5. Paste any report:
     "Findings: 15mm nodule in the right upper lobe, unchanged."

  6. Or use from Python:
     import subprocess, json
     report = "Findings: 15mm nodule in RUL."
     result = subprocess.run(
         ["ollama", "run", "radassist", report],
         capture_output=True, text=True
     )
     data = json.loads(result.stdout)
     for entry in data:
         print(f"  {{entry['variable']}}: {{entry['value']}}")
{'='*60}
""")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 11 — Emergency save (run anytime if worried about timeout)            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# # Uncomment and run to force-save right now:
# EMERGENCY_DIR = os.path.join(DRIVE_SAVE_DIR, "emergency_save")
# os.makedirs(EMERGENCY_DIR, exist_ok=True)
# model.save_pretrained(EMERGENCY_DIR)
# tokenizer.save_pretrained(EMERGENCY_DIR)
# print(f"✅ Emergency save → {EMERGENCY_DIR}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CELL 12 — Resume from checkpoint after Colab crash                         ║
# ║  Uncomment ALL lines, run, then skip to Cell 8 or Cell 10                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# import unsloth  # Must be first!
# from google.colab import drive
# drive.mount("/content/drive")
# import os, time, json, ast, traceback
# DRIVE_SAVE_DIR = "/content/drive/MyDrive/RadAssist"
#
# # List all saved checkpoints
# for dirname in ["checkpoints_full", "checkpoints", "emergency_save"]:
#     cp_dir = os.path.join(DRIVE_SAVE_DIR, dirname)
#     if os.path.exists(cp_dir):
#         print(f"📁 {dirname}: {sorted(os.listdir(cp_dir))}")
#
# # Load latest full training checkpoint
# CP_DIR = os.path.join(DRIVE_SAVE_DIR, "checkpoints_full")
# checkpoints = sorted([d for d in os.listdir(CP_DIR) if d.startswith("checkpoint-")])
# if checkpoints:
#     latest = os.path.join(CP_DIR, checkpoints[-1])
#     print(f"\n🔄 Loading: {latest}")
#     from unsloth import FastLanguageModel
#     model, tokenizer = FastLanguageModel.from_pretrained(
#         model_name=latest, max_seq_length=2048, load_in_4bit=True,
#     )
#     tokenizer.chat_template = (
#         "{{ bos_token }}"
#         "{% for message in messages %}"
#         "{% if message['role'] == 'user' %}[INST] {{ message['content'] }} [/INST]"
#         "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
#         "{% endif %}{% endfor %}"
#     )
#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
#     print(f"✅ Resumed from {checkpoints[-1]}")
#     print("→ Run Cell 8 (preview) or Cell 10 (export)")
