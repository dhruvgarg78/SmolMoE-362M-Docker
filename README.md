# **SmolMoE-864×30 (Top-2 MoE, RoPE, MLHA) — README**

A compact Mixture-of-Experts (MoE) language model designed to demonstrate architecture design, rigorous parameter accounting, and Dockerized client–server serving.

> **Project status:** Training is **intentionally incomplete**. I checkpointed to exhibit engineering discipline and understanding—not to polish quality on a short run.

---

## **Demo Video (Docker Client ↔ Server)**

[![SmolMoE Docker Client-Server Demo](https://img.youtube.com/vi/_9ZapS2cedY/0.jpg)](https://www.youtube.com/watch?v=_9ZapS2cedY)

## **Hugging Face Model Card**

**Link:** https://huggingface.co/spaces/dhruv78/MOE_SmolLM

**Screenshot:** Hugging Face Inference in Action

![Hugging Face Inference in Action](image.png)

---

## **Configuration Overview**

- **Hidden size (H):** `864`  
- **Layers (L):** `30`  
- **Heads:** `9`  
- **Intermediate (I):** `1536`  
- **MoE:** `8` experts, **Top-2** routing **plus a shared expert**  
- **MoE layers:** `{4, 8, 12, 16, 20, 24, 28}` (7 total)  
- **Seq length (T):** `256` with **K/V compression** to `T′ = 32` (MLHA)  
- **Vocab (V):** `50,272`  
- **Norm/Pos:** **RMSNorm**, **RoPE**  
- **Linear layers:** `bias=False`  
- **Weight tying:** token embedding ↔ LM head  
- **Precision accel:** `torch.set_float32_matmul_precision('high')`

---

## **Exact Parameter Accounting**

All calculations assume `bias=False` on Linear layers and a **tied** token embedding and LM head.

### **Symbols**
- H = 864, I = 1536, V = 50,272, L = 30  
- MLHA compression: T -> T′ = T/8 = 32

### **Embeddings (tied with LM head)**
- Token embedding: V × H = 50,272 × 864 = **43,435,008**  
- LM head is **tied** → **no extra parameters**

### **Per Transformer Block — Shared Components**
- RMSNorms: 2 × H = **1,728**  
- Attention (q, k, v, o): 4 × H × H = 4 × 864 × 864 = **2,985,984**  
- K/V sequence compression (T→T′): 2 × (32 × 256) = **16,384**

**Subtotal (attn + norms):** 2,985,984 + 16,384 + 1,728 = **3,004,096**

### **Dense FFN (used in non-MoE blocks and inside each expert)**
- H → I: 864 × 1536 = 1,327,104  
- I → H: 1536 × 864 = 1,327,104  
**Dense FFN total:** **2,654,208**

### **Dense Block Total**
- 3,004,096 + 2,654,208 = **5,658,304**

### **MoE Block (Top-2 + shared expert)**
- Experts: 8 × 2,654,208 = **21,233,664**  
- Shared expert: +**2,654,208**  
- Gating (H → 8): 864 × 8 = **6,912**

**MoE FFN subtotal:** 21,233,664 + 2,654,208 + 6,912 = **23,894,784**  
**MoE Block total:** 3,004,096 + 23,894,784 = **26,898,880**

### **Sum Across 30 Layers**
- **MoE layers (7):** 7 × 26,898,880 = **188,292,160**  
- **Dense layers (23):** 23 × 5,658,304 = **130,140,992**  
- **All blocks:** 188,292,160 + 130,140,992 = **318,433,152**

### **Final RMSNorm**
- **864**

### **Grand Total**
**Total params = 43,435,008 + 318,433,152 + 864 = 361,869,024**

### **“Active params per token” at inference (MoE path)**
Top-2 routing **plus shared** → **3 experts** active per MoE layer.

- Active per **MoE layer**: attn+norms (3,004,096) + 3 × dense-FFN (3 × 2,654,208) + gating (6,912) = **10,973,632**  
- Active per **dense layer**: **5,658,304**

Across all layers + final norm:  
7 × 10,973,632 + 23 × 5,658,304 + 864 = **206,957,280**

> Note: the full 43.4M embedding matrix isn’t “active” per token; a single row is looked up.

---

## **Training Protocol**

- **Checkpointing:** every **500** steps  
- **Resume:** from **step 5,500** → **step 6,000**  
- **Objective here:** demonstrate MoE implementation, logging, and infra—not final convergence

### **Representative Console Output (verbatim)**

```text
[Step 6000] Loss: 6.5272 | PPL: 683.45 | Aux: 7.0307: 100%|█████████▉| 499/500 [05:41<00:00,  1.49it/s]Checkpoint saved to /content/drive/MyDrive/moe_checkpoints/model_step_6000.pt
[Argmax (Greedy) @ Step 6000]  for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for for
[Temperature=0.8 @ Step 6000]  educators, business ourity and learners

In this end of our history history standards the complexities



Let room world world. By examining is crucial valuable valuable trends rates andin city, we w
[Top-K=50 @ Step 6000] ’’ unique challenges, and valuable insights insights and computer computer computer future future care future computer computer computer computer computer computer computer computer computer to this c
[Step 6000] Loss: 6.5272 | PPL: 683.45 | Aux: 7.0307: 100%|██████████| 500/500 [14:43<00:00,  1.77s/it] [Top-K=50 + Temp=0.8 @ Step 6000]  and the that can gain valuable valuable insights insights insights our our data new opportunities for for that more complex complex historical various change change change change change change for th
```

**Blunt assessment:** loss and perplexity remain high; samples show repetition and collapse under greedy/top-k. This is expected for a short, early run. The deliverable is the **architecture + infra**.

---

## **Engineering Optimizations**

- **RMSNorm + Pre-Norm** blocks (stable training)  
- **RoPE** positional encoding  
- **MLHA** attention with **K/V sequence compression** (T → T′ = T/8)  
- **Bias-free** Linear layers (param/memory reduction)  
- **Weight tying** (embedding ↔ head)  
- **High matmul precision** for PyTorch matmuls

---

## **Dockerized Client–Server Inference**

I served the **latest trained LLM** in one container (**server**) and dispatched prompts from a separate container (**client**). The client calls `POST /generate` on the server and prints the result.

### **Commands**

**Build & start server:**
```bash
docker compose up --build server
```

**Interactive client session:**
```bash
docker compose run --rm client
# then type your prompt when asked
```

---

## **Repository Structure**

```text
Assignment 14/
├─ .dockerignore
├─ docker-compose.yml
├─ client/
│  ├─ Dockerfile
│  ├─ requirements.txt
│  └─ app/
│     └─ client.py
└─ server/
   ├─ .dockerignore
   ├─ Dockerfile
   ├─ requirements.txt
   ├─ app/
   │  ├─ server.py
   │  └─ weights/
   │     └─ model.pt          (~4.34 GB added to .gitignore)
   └─ model/
      ├─ __init__.py
      ├─ config.py
      ├─ inference.py
      ├─ model.py
      └─ layers/
         ├─ __init__.py
         ├─ expert_mlp.py
         ├─ gating.py
         ├─ mlha_attention.py
         ├─ moe_block.py
         ├─ rmsnorm.py
         ├─ rope.py
         └─ transformer_block.py
```


