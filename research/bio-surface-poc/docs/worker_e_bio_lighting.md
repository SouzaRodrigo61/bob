# Worker E — Biological Lighting (Gate G0/G1)

**Projeto:** Aethera — Procedural Biological Surface System  
**Branch:** `research/bio-surface-worker-e`  
**Licenca:** `MIT OR Apache-2.0 OR CC0-1.0` (0 dependencias de runtime de Houdini, UE ou Blender; 0 assets SMPL/SMPL-X)

## 1. Isolamento & Green Zone

Artefatos criados exclusivamente em `research/bio-surface-poc/`:
- [bio_lighting_candidates.slang](../shaders/bio_lighting_candidates.slang) — modulo Slang standalone com os 5 candidatos de shading biologico real-time + entry point compute `cs_eval_candidates`.
- [bio_lighting_spec.json](../contracts/bio_lighting_spec.json) — contrato JSON com schema de parametros, faixas, invariantes e matriz de validacao em 5 regimes.
- [worker_e_bio_lighting.md](worker_e_bio_lighting.md) — este relatorio tecnico de Gate G0/G1.

Zero alteracoes em `src/`, `tools/`, `stdlib/` ou qualquer arquivo de producao. Zero PNGs salvos em `brain/`.

## 2. Candidatos de Shading Biologico Real-Time

| Modelo | Funcao Slang | Fundamento fisico / paper | Recursos principais |
| --- | --- | --- | --- |
| **Skin** | `evalSkinBRDF` | Burley 2015, Penner 2011 / Jimenez 2015, Barre-Brisebois & Bouchard 2011 | Dual-lobe specular (filme oleoso/umidade `oilRoughness` + micro-rugas `microWrinkleRoughness`), split de energia `1 - F`, SSS real-time por perfil de difusao normalizado Burley/wrap RGB, transmissao backlit em tecido fino (`thickness`, crista/barbela/orelhas). |
| **Hair fibers** | `evalHairBCSDF` | Marschner et al. 2003, Chiang et al. 2016 | Lobos longitudinais `R`, `TT`, `TRT` com inclinacao de cuticula `cuticleTiltRad`; espalhamento azimutal logistico com caustica `TRT`; absorcao Beer-Lambert (`sigmaA`); clamp de conservacao de energia; filtro subpixel anti-shimmering (`pixelFootprintRad / fiberRadiusAngle`) alargando `beta_m`/`beta_n` com projecao cilindrica. |
| **Feather surfaces** | `evalFeatherBRDF` | Burley 2012 / Heitz 2014 (GGX anisotropico), Estevez & Kulla 2017 (Charlie + Ashikhmin) | Anisotropia dupla seguindo tangentes reais das barbas esquerdo/direito (`barbTangentL`, `barbTangentR`) em relacao a raquis (`sideWeight`); micro-sheen de barbulas; transmissao local restrita as bordas finas (`edgeThinness`); auto-sombreamento geometrico entre camadas sobrepostas (`bioFeatherLayerShadow`). |
| **Keratin** | `evalKeratinBRDF` | Fresnel dieletrico exato (`IOR ~1.54`, `F0 ≈ 0.0452`), Heitz 2014 | Anisotropia sutil alinhada as estrias de crescimento (`growthTangent`); desgaste/polimento na ponta (`wearGloss`); SSS curto e transmissao quente restritos a pontas finas (`tipThinness` — bicos, garras, esporas, placas). |
| **Iridescent structures** | `evalIridescenceBRDF` | Belcour & Barla 2017, interferencia Airy thin-film + modulacao Bragg | Reflexao espectral thin-film RGB (610 / 540 / 460 nm) dependente de angulo real via half-vector (`voh`) e refracao de Snell; inversao de fase `PI` quando `n_film < n_base`; suporte a meio ar (`1.0`) ou agua (`1.333`); pico construtivo multicamada Bragg (`braggStrength`, `braggLayers`) para foices preto-esmeralda de galo e escamas de peixe. |

### Regra anti-slop para penas (`evalFeatherBRDF`)

O modelo de penas proibe explicitamente disfarcar defeitos estruturais com AO assado ou ruido procedural exagerado:
1. O auto-sombreamento (`bioFeatherLayerShadow`) deriva diretamente da altura de sobreposicao geometrica (`layerOverlapHeight`), profundidade sob a camada vizinha (`layerDepth`) e elevacao da luz (`dot(n, l)`).
2. Nao ha termo de AO assado nem perturbacao artificial de rugosidade/normal para esconder frestas de geometria.
3. A transmissao backlit e confinada a `edgeThinness` (bordas/pontas), mantendo a raquis estruturalmente opaca.

## 3. Matriz de Validacao em 5 Regimes de Iluminacao

| # | Regime | Direcao / geometria | Criterio objetivo de aprovacao |
| --- | --- | --- | --- |
| 1 | **Luz frontal** (`frontal`) | `[0.0, 0.35, 0.94]`, elev. `20.5°`, amb. `0.20` | Separacao nitida entre os 2 lobos especulares da pele; banda `R` deslocada no pelo; split anisotropico simetrico esquerdo/direito na pena; brilho dieletrico `IOR ~1.54` na queratina; cor base da iridescencia coerente com `filmThicknessNm`. |
| 2 | **Luz rasante** (`grazing`) | `[0.94, 0.14, 0.31]`, elev. `8.0°`, amb. `0.12` | Subida suave de Fresnel na pele; filtro subpixel do pelo sem shimmering nem NaN; `layerVis < 0.7` em camadas ocluidas da pena + sheen Charlie; shift de cromaticidade da iridescencia `> 0.05` vs frontal. |
| 3 | **Contra-luz** (`backlight`) | `[0.0, 0.25, -0.97]`, elev. `14.5°`, amb. `0.15` | Razao R/B elevada (`>= 1.8`) em tecido fino de pele (`thickness <= 0.25`); dominio do lobo `TT` no pelo com calor Beer-Lambert; contraste entre borda fina transmissiva e nucleo opaco na pena; brilho curto apenas na ponta da queratina. |
| 4 | **Sol direto** (`direct_sun`) | `[0.42, 0.78, 0.46]`, elev. `51.3°`, `0.53°`, amb. `0.10` | Pico especular de oleo nitido sem clipar energia; separacao clara `R` vs `TRT` no pelo; fita anisotropica limpa na pena; pico Bragg esmeralda/ciano na base escura da iridescencia sem lavagem difusa. |
| 5 | **Ambiente difuso / nublado** (`overcast_diffuse`) | `[0.0, 0.92, 0.39]`, elev. `67.0°`, amb. `0.75` | Leitura anatomica preservada na pele sem aspecto cinza lamacento; energia equilibrada no pelo sem colapso de bandas; estrutura da pena legivel apenas por anisotropia + sheen (provando ausencia de AO assado); queratina acetinada distinguivel da pele fosca. |

## 4. Verificacao de Compilacao Slang

Compilador testado: `slangc 2026.24.2` (`/Users/rodrigosouza/.local/bin/slangc`).  
Diretorio temporario: `/tmp/bob-runs/worker-e/` (removido apos verificacao).

| Target | Comando | Resultado | Tamanho |
| --- | --- | --- | --- |
| Metal MSL | `slangc research/bio-surface-poc/shaders/bio_lighting_candidates.slang -target metal -entry cs_eval_candidates -stage compute -o /tmp/bob-runs/worker-e/bio_lighting_candidates.metal` | **Exit 0, 0 erros, 0 warnings** | `23.9 KB` |
| Vulkan SPIR-V | `slangc research/bio-surface-poc/shaders/bio_lighting_candidates.slang -target spirv -entry cs_eval_candidates -stage compute -o /tmp/bob-runs/worker-e/bio_lighting_candidates.spv` | **Exit 0, 0 erros, 0 warnings** | `27.2 KB` |

## 5. Prontidao Gate G0/G1 & Handoff

- **Pronto para integracao read-only (G1 -> G2):** structs e assinaturas publicas estao estabilizados no modulo `bio_lighting_candidates` e refletidos em `bio_lighting_spec.json`.
- **Pendente para etapa seguinte (fora do escopo do Worker E):** acoplamento dos buffers/materiais ao renderer de producao (`src/`/`tools/slang/`), execucao GPU real com renders nos 5 regimes e calibracao visual com juiz quantitativo.
