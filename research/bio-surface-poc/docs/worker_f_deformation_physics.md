# AETHERA — Worker F: Deformation & Physics (Gate G0/G3 Design)

> **Status:** Draft specification (Gate G0 design → Gate G3 validation contract)  
> **Contract:** [`contracts/deformation_physics_spec.json`](../contracts/deformation_physics_spec.json)  
> **Depends on:** `aethera.bio_surface.core@1.0.0` (Worker A)  
> **License boundary:** 100% clean-room MIT / Apache-2.0 / CC0-1.0. Zero runtime dependencies on Houdini, Unreal Engine, or Blender. Zero SMPL / SMPL-X / copyleft assets.

---

## 1. Princípio Arquitetural: 2 Fases (Cinemática Determinística → Dinâmica Secundária)

Todo sistema biológico procedural (penas, pelos, escamas) falha em produção quando física é ligada antes de o *binding* e a cinemática estarem matematicamente fechados. A arquitetura do Worker F separa estritamente:

- **Fase 1 — Cinemática Determinística (Obrigatória / Gate G0→G1):**
  Não depende de histórico temporal instável nem de solvers iterativos lentos. Garante `0` drift, `0` swimming, `0` flip de quaternião, `0` rasgo/buraco em asas e cauda, e `0` penetração de raiz ou haste na pele.
- **Fase 2 — Dinâmica Secundária (Opcional / Pós-validação da Fase 1):**
  Só pode ser habilitada **após** todos os invariantes da Fase 1 passarem. Roda em passo fixo determinístico e **sempre** re-aplica as travas de colisão e ângulo da Fase 1 após cada passo, de modo que a física nunca consiga quebrar o binding.

```mermaid
flowchart LR
    A["Rest Pose + SurfaceAnchor (80B)"] --> B["P1.1 Barycentric Root Binding"]
    B --> C["P1.2 Guide Deformation (RMF + Quat)"]
    C --> D["P1.3 Feather Articulation (Wing/Tail Fan)"]
    D --> E["P1.4 Skin Collision Projection (Tiers 0–3)"]
    E -->|"Gate: Phase 1 invariantes OK"| F["P2.1 Procedural Wind"]
    F --> G["P2.2 Groom Compression & Recovery"]
    G --> H["P2.3 Feather Lifting & Fluffing"]
    H --> I["Re-clamp Tier 0–3 (0 clipping / 0 detachment)"]
    I --> J["Gate G3: 60s Temporal Validation"]
```

### Pontos de Reuso no Bob Atual
| Primitiva existente no repo | Uso no Worker F |
| --- | --- |
| `src/rig.rt` (`Quat`, `Motion`, `Bone`, `Rig`, `Quat::half`) | Turnos de junta, half-turn blending entre osso e pai para evitar colapso de cotovelo/pulso. |
| `src/anim.rt` (`Spring::swing`, `Tip`, `Swing`) | Solução analítica exata do oscilador harmônico amortecido (nunca explode com rigidez alta) e modelo de raio de evitação (`Tip.does == 2`). |
| `src/proc_plumage.rt` (`eval_plumage_3d`, `eval_down_3d`) | Avaliação de micro-estrutura de barba/raquis compatível com o `deformed_TBN` estável. |
| `bio_surface_contract.json` (Worker A) | `SurfaceAnchor` (80 B), `GroomGuideControl` (48 B), `GroomGuidePoint` (32 B), `DeformationBinding` (48 B), `SilhouetteEnvelopeSample` (32 B). |

---

## 2. Fase 1 — Cinemática Determinística (Obrigatória)

### 2.1 Barycentric Root Binding (`tri_id + bary_uv + rest_TBN → deformed_TBN`)

Cada raiz é identificada de forma imutável por `SurfaceAnchor.root_id = SplitMix64(seed, region_id, tri_id, local_idx)`. A âncora `(tri_id, bary_u, bary_v)` nunca é recalculada por espaço de tela ou distância de câmera.

- **Posição deformada:**
  $$p_{\text{def}} = w_0 v_0 + w_1 v_1 + w_2 v_2, \quad w_0 = 1 - u - v, \; w_1 = u, \; w_2 = v$$
- **Normal deformada:**
  $$n_{\text{def}} = \operatorname{normalize}(w_0 n_0 + w_1 n_1 + w_2 n_2)$$
  Se $\|n_{\text{def}}\| < 10^{-6}$, usa-se a normal geométrica da face $\operatorname{normalize}((v_1 - v_0) \times (v_2 - v_0))$.
- **Base ortonormal `deformed_TBN`:**
  1. Projeta-se a tangente mapeada pelas arestas do triângulo deformado no plano perpendicular a $n_{\text{def}}$ (Gram-Schmidt).
  2. Calcula-se $b_{\text{def}} = h \cdot (n_{\text{def}} \times t_{\text{def}})$, preservando a chiralidade (*handedness* $h \in \{-1, +1\}$) do `rest_TBN`.
  3. **Fallback de triângulo degenerado:** se a área do triângulo for $< 10^{-10}\text{ m}^2$, transporta-se o último `TBN` válido pelo menor arco `Quat::between(n_prev, n_def)`.
- **Regra para penas de voo:** rêmiges primárias/secundárias e retrizes da cauda usam `RigidBoneJoint` ou `HybridRootRigid` (raiz ancorada/rígida sem esticar como borracha na dobra do osso).

**Invariantes:** `root_drift <= 1e-5 m`, `root_swimming <= 0.25 px`, erro de ortonormalidade `<= 1e-4`, `0` inversões de *handedness*.

### 2.2 Guide Deformation (Sem Flip de Quaternião nem Torção Singular)

Guias esparsas (`GroomGuideControl` / `GroomGuidePoint`) dirigem a interpolação das penas e pelos densos.

- **Rotation-Minimizing Frame (Bishop / parallel transport):** proíbe-se Frenet-Serret ao longo da curva da guia (que sofre flip de $180^\circ$ em pontos de inflexão). Cada ponto propaga o frame anterior pelo menor arco de rotação entre tangentes consecutivas.
- **Canonicalização de hemisfério:** antes de qualquer soma ponderada ou *slerp* entre quaterniões pais, garante-se $q_i \cdot q_{\text{ref}} \ge 0$ (invertendo $q_i \leftarrow -q_i$ se negativo).
- **Transporte de delta:** o filho carrega seu offset angular de repouso $q_{\text{child\_rest\_delta}}$ e aplica:
  $$q_{\text{def}} = q_{\text{child\_rest\_delta}} \otimes \operatorname{normalize}\!\left(\sum_i w_i \, q_{i,\text{canon}}\right)$$
- **Guarda antípoda e limite de torção:** se a norma da soma cair abaixo de um limiar seguro, usa-se o guia pai de maior peso; torção acumulada é limitada a `±60°` (`1.0472 rad`) salvo override de trato anatômico.

**Invariantes:** `quaternion_flip_count == 0`, `singular_twist_events == 0`, salto angular entre frames `<= 0.35 rad`.

### 2.3 Feather Articulation (Asas `shoulder → elbow → wrist` e Cauda)

O objetivo é abrir e fechar o leque de penas sem rasgo (*tear*), sem buraco (*gap*) e sem *z-fighting* ao recolher a asa.

| Grupo | Osso-âncora | Modo de Binding | Faixa de abertura (spread) | Faixa recolhida (fold) | Ordem de sobreposição (shingle) |
| --- | --- | --- | --- | --- | --- |
| Primárias (`primaries`) | `wrist` | `HybridRootRigid` | `4.0° – 12.0°` | `0.2° – 1.8°` | Interna sobre externa (perfil espécie) |
| Secundárias (`secondaries`) | `elbow` | `HybridRootRigid` | `3.0° – 8.0°` | `0.2° – 1.2°` | Proximal sobre distal |
| Terciárias / Escapulares | `shoulder` | `BarycentricRoot` | `1.5° – 5.0°` | `0.1° – 1.0°` | Dorsal sobre ventral |
| Retrizes da cauda | `tail_pygostyle` | `RigidBoneJoint` | `5.0° – 14.0°` | `0.2° – 1.5°` | Par central (*deck*) sobre laterais |
| Foices da cauda (*sickles*) | `tail_pygostyle` | `HybridRootRigid` | `2.0° – 6.0°` | `0.5° – 2.0°` | Arco mediano sobre retrizes |

- **Lei de abertura contínua:** o parâmetro normalizado `ext ∈ [0, 1]` deriva continuamente dos ângulos da cadeia `shoulder → elbow → wrist`.
- **Zona de transição suave:** entre `elbow` e `wrist` (e entre `shoulder` e `elbow`), aplica-se interpolação *smoothstep* para evitar abertura de fenda ("rasgo") no encontro entre primárias e secundárias.
- **Condição anti-buraco:** o espaçamento angular entre duas penas adjacentes satisfaz $\Delta\theta \le \theta_{\text{vane}} \cdot (1 - 0.18)$ (overlap mínimo de `18%` mesmo em abertura máxima).

### 2.4 Colisão com Pele Subjacente (4 Tiers em Cascata)

Projeção rápida e unilateral (somente para fora da pele), preservando o comprimento de arco da raquis para que penas escorreguem sobre o corpo em flexão extrema (pescoço, coxa, axila da asa, base da cauda) sem encolher nem atravessar a malha.

| Tier | Nome | Alvo | Custo | Regra |
| --- | --- | --- | --- | --- |
| **0** | `root_anchor_clamp` | Raiz (`t = 0`) | `O(1)` | `dot(p_root_offset, n_def) >= 0.0` (zero penetração na raiz). |
| **1** | `analytical_proxy_capsules` | Tronco, pescoço, coxas, ossos da asa | `O(k)` | Empurra amostra para `radius + skin_margin_m` (mesmo princípio de `Tip` em `src/anim.rt`). |
| **2** | `coarse_deformed_sdf` | Tronco e dobras | `O(1)` lookup | Se `sdf(p) < skin_margin_m`, desloca por `grad(sdf) * (skin_margin_m - sdf(p))`. |
| **3** | `narrow_phase_triangle_projection` | Flexão extrema (pescoço, coxa, axila) | `O(log N)` BVH local | Projeção contra a normal do triângulo mais próximo + re-projeção inextensível da haste (`erro <= 1%`). |

**Margem padrão:** `skin_margin_m = 0.001 m` (`1 mm`), máximo de `3` iterações de projeção.

---

## 3. Fase 2 — Dinâmica Secundária (Opcional — Pós-Fase 1)

Ativada apenas quando `phase_1_all_invariants_passed == true`. Usa o oscilador harmônico amortecido analítico (`Spring::swing` em `src/anim.rt`) em passo fixo (`dt = 1/60 s`, máx. `2` substeps), garantindo estabilidade incondicional e reprodutibilidade ao fazer *scrub* ou re-executar uma captura de 60s.

### 3.1 Vento Procedural Coerente
- Campo de turbulência espacial livre de divergência (*curl noise*) combinado com frentes de rajada (*gust fronts*).
- **Acoplamento por rigidez da raquis:** frequência natural $\propto \sqrt{k_{\text{rachis}}}$ e deflexão máxima $\propto F_{\text{drag}} / k_{\text{rachis}}$:
  - Primárias de voo: `7.0–12.0 Hz`, `damp = 0.65`, bend máx. `8°`.
  - Secundárias de voo: `5.5–9.5 Hz`, `damp = 0.60`, bend máx. `12°`.
  - Foices da cauda (*sickles*): `2.2–4.5 Hz`, `damp = 0.42`, bend máx. `28°`.
  - Contorno corporal: `4.0–8.0 Hz`, `damp = 0.58`, bend máx. `18°`.
  - Penugem / *hackles*: `3.0–6.0 Hz`, `damp = 0.50`, bend máx. `24°`.
- **Arrasto anisotrópico:** força proporcional a $(v_{\text{rel}} \cdot N_{\text{vane}})$ e área da barba, com fase decorrelacionada por hash de `root_id`.

### 3.2 Compressão e Recuperação de Groom
- Acionada quando a asa fecha contra o flanco, em dobras de pescoço/coxa ou por proxy de contato externo.
- Amortecimento assimétrico (viscoelástico): `attack_damp = 0.85` (comprime rápido no contato) e `release_damp = 0.55` (recupera suavemente em `0.18–0.45 s` sem *overshoot* ou *popping*).
- Transição $C^1$ com banda de histerese na saída do contato; compressão máxima `65%`.

### 3.3 Levantamento e Eriçamento de Penas (`feather lifting and fluffing`)
- Controle `erection ∈ [0.0, 1.0]` por trato anatômico (ex.: galo em ataque/exibição, termorregulação no frio, alarme, chacoalhar pós-batida de asa).
- Rotação local de *pitch* em torno da tangente da base:
  $$\Delta\text{pitch} = \text{erection} \cdot \theta_{\max}(\text{tract\_id}) + \text{micro\_jitter}(\text{root\_id})$$
- Limites angulares por trato: `neck_hackles = 42°`, `saddle_cape = 35°`, `breast_fluff = 28°`, `tail_coverts = 30°`, `wing_remiges = 6°`.
- Travas obrigatórias: raiz permanece travada em `SurfaceAnchor`, envelope de vizinhos evita auto-interseção, e `SilhouetteEnvelopeSample` expande proporcionalmente ao `erection`.

---

## 4. Integração com Gate G3 (Sequência de 60 Segundos)

A sequência G3 (`60 s`, `1800` frames @ `30 fps` ou `3600` frames @ `60 fps`) é dividida em 4 cenários obrigatórios de `15 s` cada:

| ID | Cenário | Duração | Foco de verificação |
| --- | --- | --- | --- |
| `g3.walk_stride` | Caminhada (`Walk/Stride`) | `15 s` | Zero-slip no binding, colisão na dobra da coxa, inércia de peito/fluff, estabilidade do bob de cauda. |
| `g3.turn_bank` | Curva (`Turn/Bank`) | `15 s` | Contra-estabilização de pescoço, arrasto lateral de vento, leque de direção da cauda, zero flip de quaternião. |
| `g3.wing_flap` | Batida de asas (`Wing Flap & Fold`) | `15 s` | Abertura/fechamento `shoulder→elbow→wrist`, zero rasgo/buraco, compressão e recuperação contra o flanco. |
| `g3.camera_orbit` | Órbita de câmera `360°` | `15 s` | Ausência de *popping* temporal, histerese de LOD, continuidade de silhueta e ângulos rasantes sem *shimmer*. |

### Métricas Objetivas Pass/Fail (Todas Bloqueadoras)

| Métrica | Regra | Severidade |
| --- | --- | --- |
| `root_detachment_max_m` | `<= 0.00001 m` (`0.01 mm`) | blocker |
| `root_swimming_px_drift` | `<= 0.25 px` | blocker |
| `quaternion_flip_count` | `== 0` | blocker |
| `wing_fan_tear_count` | `== 0` | blocker |
| `wing_fan_unintended_gap_max_m` | `<= 0.0 m` | blocker |
| `skin_clipping_root_count` | `== 0` | blocker |
| `skin_clipping_rachis_max_depth_m` | `<= 0.0005 m` (`0.0 m` no LOD 0) | blocker |
| `temporal_popping_events` | `== 0` | blocker |
| `determinism_hash_mismatch_count` | `== 0` (2 execuções com mesma seed) | blocker |
| `phase2_breaks_phase1_invariants` | `== 0` (ligar Fase 2 não pode violar Fase 1) | blocker |

---

## 5. Limites de Escopo e Exclusões

- **Dentro da Green Zone do Worker F:** especificação arquitetural e contrato JSON em `research/bio-surface-poc/`.
- **Fora do escopo deste worker:** qualquer edição em `src/`, `tools/`, `stdlib/`, `.github/workflows/`, geração de PNGs em `brain/`, ou dependência de runtime externo (Houdini/UE/Blender/SMPL).
