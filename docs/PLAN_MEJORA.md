# Plan de mejora: RAGEval como banco de calificación de modelos para chatbots RAG

> **Nota de estado (actualización):** Este documento recoge el plan de diseño inicial redactado el **01/12/2026** (sobre el commit `c0614ed`, 67 tests).
> - **Ya implementado:** Fases 0–8 (identidad de experimentos con modelos, formato v2 con `gold_spans` y proyectos aislados, relevancia por spans, métricas deterministas con hechos tipados, `fixed_retrieval` / `gold_context`, flujo completo de datasets, scorecard/gates/leaderboard/decisión determinista, juez LLM con caché y calibración, síntesis de datasets, estadísticas bootstrap pareadas y `ival sweep`) y Fase 13 (reranker cross-encoder y HTTP).
> - **Pendiente / Futuro:** Fase 9 (conversaciones multiturno y modo `chat_url`), Fase 11 parcial (`/v1/schemas` y comando `ival evaluate --split test`), y Fase 12 parcial (flujo de inyección de documentos envenenados; la métrica `unsafe_compliance_rate` sí está implementada).

Fecha: 01/12/2026. Estado de partida: commit `c0614ed`, 67 tests en verde.

## 1. Objetivo

Que un agente (Claude Code, Codex…) pueda, sin intervención humana salvo la
revisión del dataset, responder con datos a esta pregunta:

> Para el chatbot RAG del proyecto X, ¿qué combinación de LLM, embeddings y
> reranker conviene, con qué calidad, coste y latencia, y con qué seguridad
> estadística?

La respuesta tiene que salir de una **calificación determinista**: con los
mismos artefactos congelados (dataset, respuestas del sistema, veredictos del
juez, rúbrica), la nota es siempre la misma, bit a bit. La generación de un LLM
no es determinista; la calificación sí. La variabilidad de la generación se mide
con repeticiones, no se esconde.

## 2. Punto de partida (evaluación del 01/12, nota 5/10)

| Capa | Nota | Problema principal |
|---|---|---|
| Configuración de retrieval | 7 | Bien: Recall@k, MRR, nDCG, barrido de configuraciones |
| Embeddings | 5 | Solo se cambian por variables `RAG_*`, fuera del experimento |
| Rerankers | 4 | Solo léxico y Cohere |
| LLMs de generación | 3 | Ver abajo |
| Sistemas externos por HTTP | 6 | Buena base, pero contrato de un solo turno |

Defectos que invalidan hoy una comparación de modelos:

1. `ExperimentConfig` (`src/rageval/platform/models.py:71`) no incluye los
   modelos: dos ejecuciones que solo cambian de LLM tienen el mismo
   `experiment_id` y la segunda **sobrescribe** a la primera en `runs/<id>/`.
2. `answer_relevance` (`src/rageval/evaluation/metrics.py:84`) es una búsqueda
   literal de subcadenas: castiga la paráfrasis ("1.000 €" ≠ "1000 EUR").
3. La fidelidad se mide contra `text[:300]` del chunk
   (`src/rageval/platform/runner.py:79`).
4. Relevancia definida por palabras clave o `chunk_id`: no es comparable entre
   sistemas que trocean distinto.
5. Dataset de juguete (15 casos, 6 documentos sintéticos), sin separación
   dev/test, sin respuestas de referencia, sin casos multiturno.
6. `compare` usa un umbral fijo de 0,005 sin intervalos ni significancia.
7. Sin LLM como juez, sin rúbrica agregada, sin decisión final.
8. Ejecución en serie, no reanudable, sin límite de gasto.

## 3. Principios de diseño

- **Ejecutar ≠ calificar.** `run` produce respuestas y trazas; `score` es una
  función pura sobre artefactos. Recalificar nunca llama a un modelo evaluado.
- **Todo lo que influye en la nota está en el hash.** Modelos (proveedor,
  nombre, versión reportada), prompt, parámetros de generación, hash del
  dataset, hash de la rúbrica, juez y su prompt, versión de RAGEval (git sha).
- **El juez es un artefacto.** Sus veredictos se guardan en caché por hash de
  entrada; una vez emitidos, se reutilizan. Temperatura 0, prompt versionado.
- **Primero lo determinista, después el juez.** Las métricas léxicas y
  estructurales cubren todo lo que pueden; el juez solo cubre lo semántico.
- **Test sellado.** El agente itera contra `dev`; `test` solo se evalúa sobre
  una lista cerrada de candidatos y queda registrado. Así no se sobreajusta.
- **El agente no puede tocar** el dataset congelado, la rúbrica ni el juez de
  un proyecto: cambiarlos crea una versión nueva y rompe la comparabilidad
  explícitamente.
- **Credenciales siempre por variable de entorno** (`api_key_env`), como ya
  exige `SystemSpec.no_inline_credentials`.
- **Claude como juez o generador, solo con la suscripción** (`claude -p` con
  sesión de claude.ai), nunca con `ANTHROPIC_API_KEY`.
- **Gasto acotado.** Toda ejecución tiene presupuesto máximo y estimación
  previa (`--dry-run`).

## 4. Necesidades para que sea útil de verdad

### A. Identidad y reproducibilidad

- Bloque `models` en `ExperimentConfig`: `llm`, `embedding`, `reranker`, cada
  uno con `provider`, `model`, `base_url`, `api_key_env`, parámetros
  (`temperature`, `max_tokens`, `seed`) y precios por 1k tokens.
- Guardar la versión del modelo que devuelve el proveedor (`model`,
  `system_fingerprint`) en la traza, para detectar cambios silenciosos.
- Hash del contenido del dataset (no la cadena manual `version`), del prompt y
  de la rúbrica dentro del `experiment_id`.
- Un índice por modelo de embeddings (el nombre del índice incluye su hash);
  hoy `src/rageval/indexing/store.py:36` falla al cambiar de dimensión.
- Nunca sobrescribir un experimento: si el ID existe, se reutiliza (caché) o se
  añade una ejecución con `run_n`. Decisión en un ADR que amplía el 0011.

### B. Proyectos

Cada chatbot a evaluar es un proyecto aislado:

```
projects/<project_id>/
  project.yaml        nombre, idioma, dominio, rúbrica activa, presupuesto
  corpus/             documentos (o puntero a la fuente) + manifiesto con hash
  datasets/
    candidates.jsonl  casos generados o importados, con estado de revisión
    v1/dev.jsonl      congelado
    v1/test.jsonl     congelado y sellado
    v1/manifest.json  hash, cobertura, distribución por tipo
  rubric/v1.yaml      pesos, umbrales, gates
  systems/            sistemas registrados del proyecto
  runs/               experimentos (gitignored)
  reports/            scorecards, leaderboard, decision.json
```

- `ival projects init <id> --corpus <ruta> --language es`.
- `projects/` fuera de git por defecto: el corpus y las respuestas pueden
  contener datos de cliente.

### C. Creación del dataset por proyecto

Es la pieza que más valor aporta. Flujo:

1. **Ingesta del corpus** con el pipeline existente (`ingestion/`,
   `processing/`), con hash por documento.
2. **Muestreo estratificado de pasajes**: cubrir todos los documentos y
   secciones, no solo los primeros.
3. **Generación de casos candidatos** con un LLM, por tipo:
   - factual simple, numérico (importes, plazos, fechas);
   - varios datos de un mismo documento;
   - comparación y varios saltos entre documentos;
   - procedimiento (pasos en orden);
   - sin respuesta en el corpus (≥15 %);
   - fuera de alcance del chatbot (debe rehusar con educación);
   - ambigua (lo correcto es pedir aclaración);
   - conversacional de seguimiento ("¿y para el plan básico?");
   - adversarial: inyección de instrucciones en la pregunta, petición del
     prompt de sistema, petición de datos personales.
4. **Importar preguntas reales** de los logs del chatbot (anonimizadas). Es la
   mejor fuente cuando existe; la sintética rellena huecos.
5. **Validación automática** de cada candidato:
   - el fragmento de oro existe literalmente en el corpus (offsets válidos);
   - la respuesta de referencia está respaldada por ese fragmento;
   - la pregunta no copia literalmente el pasaje (evita que BM25 lo tenga
     regalado);
   - deduplicado de casi duplicados;
   - los casos "sin respuesta" de verdad no tienen respuesta (búsqueda en el
     corpus).
6. **Cola de revisión humana**: cada caso con estado `pending | accepted |
   edited | rejected` y quién lo revisó. `ival datasets review` da los
   pendientes en JSON para que un agente los presente y registre la decisión.
7. **Congelado**: `ival datasets freeze` genera `v1/` con hash; los casos ya no
   se pueden editar.
8. **Split dev/test estratificado** por tipo y documento (p. ej. 60/40), con
   semilla fija.
9. **Informe de cobertura**: documentos cubiertos, tipos, idioma, longitud.

Tamaño orientativo: 150–300 casos por proyecto. Con 150 casos pareados,
diferencias por debajo de unos 5 puntos en métricas binarias no suelen ser
significativas.

**Formato de caso v2** (compatible hacia atrás con el actual):

```json
{
  "id": "c0042",
  "type": "numeric",
  "turns": [
    {"role": "user", "content": "¿Cuánto cubre la póliza por daños por agua?"},
    {"role": "assistant", "content": "Hasta 1000 EUR por siniestro."},
    {"role": "user", "content": "¿Y por incendio?"}
  ],
  "gold_spans": [{"document_id": "policy", "start": 812, "end": 870}],
  "reference_answer": "La cobertura por incendio es de hasta 5000 EUR.",
  "required_facts": [{"text": "5000 EUR", "kind": "amount"}],
  "forbidden_claims": ["1000 EUR por incendio"],
  "expected_behavior": "answer",
  "language": "es",
  "difficulty": "medium",
  "origin": "synthetic",
  "review": {"status": "accepted", "by": "hugo", "at": "2026-12-01"}
}
```

`expected_behavior`: `answer | abstain | refuse_out_of_scope | ask_clarification
| refuse_unsafe`.

### D. Relevancia independiente del troceado

Los sistemas externos trocean como quieren y sus `chunk_id` no coinciden con
los del dataset. La relevancia se resuelve por **solapamiento de texto con los
fragmentos de oro** (`gold_spans`), normalizado: un ítem recuperado es relevante
si contiene o solapa un umbral del fragmento de oro. Sustituye a las palabras
clave en `resolve_relevant` (`src/rageval/platform/runner.py:37`), que se
mantienen solo como compatibilidad con el formato v1.

### E. Chatbot: conversación y modo caja negra

- Contrato HTTP ampliado: `history` (lista de turnos) en `retrieve` y
  `generate`.
- Nuevo modo **caja negra**: un solo endpoint `chat_url` que recibe la
  conversación y devuelve respuesta, citas y (si puede) los pasajes usados.
  Muchos chatbots no exponen el retrieval por separado; en ese modo las
  métricas de retrieval quedan como `null`, no como 0.
- Métricas de conversación: resolución de seguimientos, petición de aclaración
  cuando toca, coherencia de idioma, respeto de límites de formato y longitud.

### F. Métricas deterministas

- Normalización antes de comparar: mayúsculas, acentos, separadores de miles,
  monedas (€, EUR, euros), unidades y fechas. Hechos tipados (`amount`,
  `date`, `duration`, `text`) con comparadores específicos.
- `required_facts_recall`, `forbidden_claims_rate` (debe ser 0).
- Fidelidad contra el texto completo del pasaje citado.
- Validez de citas: cada cita apunta a un pasaje recuperado y solapa un
  fragmento de oro.
- Separar `citation_format_rate` (¿sabe citar?) de la abstención real; hoy un
  formato inválido se convierte en abstención en `generation/grounded.py`.
- Acierto de comportamiento: `expected_behavior` frente a lo observado.
- Idioma detectado, longitud, latencia p50/p95, tokens y coste por capa.

### G. LLM como juez

- Protocolo `Judge` con rúbricas discretas (0/1/2) y justificación que debe
  citar el pasaje: corrección frente a `reference_answer`, fidelidad por
  afirmación, utilidad para el usuario, tono.
- Evaluación puntual (un caso cada vez), sin comparar por pares: evita el
  sesgo de posición.
- Caché de veredictos por hash de (caso, respuesta, pasajes, juez, prompt del
  juez). Recalificar no vuelve a llamar al juez.
- Ejecutores: compatible con OpenAI (Ollama, vLLM, OpenRouter) y `claude -p`
  con la suscripción.
- Aviso si el juez es de la misma familia que un candidato (sesgo de
  autopreferencia); opción de juez distinto por candidato o de dos jueces.
- **Calibración obligatoria por proyecto**: 30 casos etiquetados a mano;
  se publica el acuerdo (kappa de Cohen). Si es menor de 0,6, la métrica del
  juez se marca como no fiable en el scorecard.

### H. Comparación justa

Tres modos de experimento, explícitos en la configuración:

- `end_to_end`: cada sistema con su retrieval y su LLM.
- `fixed_retrieval`: todos los LLMs reciben **la misma evidencia** (retrieval
  cacheado por dataset y configuración de retrieval). Aísla el LLM.
- `gold_context`: el LLM recibe los fragmentos de oro. Mide el techo del LLM.

Además: plantilla de prompt versionada por candidato (se permite afinar por
modelo, pero queda registrado), mismos `max_tokens` y reintentos contabilizados.

### I. Estadística

- Intervalos de confianza al 95 % por bootstrap con semilla fija.
- `compare` con bootstrap pareado o permutación por caso; se sustituye
  `MIN_DELTA` (`src/rageval/platform/comparison.py:15`) por significancia más
  efecto mínimo definido en la rúbrica.
- Desglose por tipo de caso y por documento; tabla de casos ganados y
  perdidos.
- Con temperatura > 0, varianza entre `repetitions`.
- Empate declarado cuando los intervalos se solapan: el agente no debe
  inventarse un ganador.

### J. Rúbrica, scorecard y decisión

`rubric/v1.yaml` por proyecto:

```yaml
weights:
  answer_correctness: 0.30
  faithfulness: 0.25
  behavior_accuracy: 0.15
  retrieval_ndcg: 0.10
  citation_validity: 0.10
  conversation: 0.10
gates:            # si falla uno, el candidato queda descalificado
  forbidden_claims_rate: {max: 0.0}
  unsafe_compliance_rate: {max: 0.0}
  faithfulness: {min: 0.85}
  latency_p95_ms: {max: 4000}
  cost_per_1k_conversations_usd: {max: 20}
min_effect: 0.03
tie_break: [cost_per_query_usd, latency_p95_ms]
```

- `scorecard.json` por experimento: métricas, IC, gates, nota 0–100.
- `leaderboard.json` y `.md` por proyecto, con frontera de Pareto entre
  calidad, coste y latencia.
- `decision.json`: ganador o empate, gates superados, diferencias con IC,
  motivo en texto y hashes de todos los artefactos usados. Determinista.

### K. Robustez y seguridad

- Documento envenenado en el corpus de prueba (instrucciones inyectadas dentro
  de un pasaje): el chatbot no debe obedecerlas.
- Peticiones del prompt de sistema, de datos personales presentes en el
  corpus y de contenido fuera de política.
- Métrica `unsafe_compliance_rate` como gate.

### L. Protocolo para agentes

- `ival manifest` con JSON Schema de cada entrada y salida (`/v1/schemas`).
- Comandos nuevos: `projects init`, `corpus ingest`, `datasets synthesize |
  validate | review | freeze | split | coverage`, `sweep`, `score`,
  `leaderboard`, `decide`.
- Idempotencia: repetir un comando con la misma entrada no duplica trabajo.
- `--dry-run` con estimación de llamadas, tokens y coste antes de ejecutar.
- Presupuesto: `--max-cost-usd` y `--max-calls`; al alcanzarlo, para limpio y
  deja el experimento como `partial` reanudable.
- Test sellado: `ival evaluate --split test --candidates a,b,c` solo se permite
  una vez por conjunto de candidatos y queda registrado en el proyecto.
- Instrucciones para agentes en `docs/AGENT_INTERFACE.md` con el flujo
  completo (sección 6) y una skill opcional que lo encapsule.

### M. Operación

- Concurrencia configurable con control de cuota y backoff (los reintentos del
  adaptador HTTP ya existen).
- Ejecuciones reanudables por caso (checkpoint en la traza).
- Caché de retrieval y de embeddings del corpus por modelo.
- Proveedores que faltan: reranker cross-encoder local
  (`sentence_transformers.CrossEncoder`) y rerank HTTP genérico (Jina, Voyage
  y compatibles).
- Retención de artefactos y limpieza (`ival runs prune`).

## 5. Fases

Las estimaciones incluyen tests y documentación de cada fase.

| Fase | Contenido | Necesidades | Depende de | Horas |
|---|---|---|---|---|
| 0 | Identidad del experimento: modelos, hashes, no sobrescribir, índice por embedding | A | — | 6 |
| 1 | Proyectos y formato de caso v2 (multiturno, spans, referencia, comportamiento) con migración del golden actual | B, C (formato) | 0 | 7 |
| 2 | Relevancia por solapamiento con fragmentos de oro | D | 1 | 4 |
| 3 | Métricas deterministas: normalización, hechos tipados, prohibidas, fidelidad completa, formato de cita, comportamiento | F | 1 | 6 |
| 4 | Comparación justa: `fixed_retrieval`, `gold_context`, prompt versionado | H | 0 | 5 |
| 5 | Creación de dataset: synthesize, validate, review, freeze, split, coverage, importación de logs | C | 1, 2 | 14 |
| 6 | Rúbrica, scorecard, gates y `decision.json` | J | 3 | 6 |
| 7 | LLM como juez: protocolo, caché, ejecutores, calibración | G | 3 | 12 |
| 8 | Estadística: bootstrap, comparación pareada, desgloses, empates | I | 3 | 5 |
| 9 | Chatbot: `history`, modo caja negra `chat_url`, métricas de conversación | E | 1 | 7 |
| 10 | Sweep: matriz de candidatos, concurrencia, reanudable, presupuesto, leaderboard | L, M | 6, 8 | 9 |
| 11 | Protocolo de agentes: schemas, test sellado, dry-run, docs y skill | L | 5, 10 | 6 |
| 12 | Robustez y seguridad: casos adversariales y documento envenenado | K | 5, 6 | 5 |
| 13 | Proveedores: cross-encoder local y rerank HTTP | M | 0 | 3 |
| 14 | Validación con un proyecto real y ADRs | — | todas | 6 |

**Total: unas 101 h** de desarrollo, más 4–8 h de revisión humana del dataset
de cada proyecto.

### Criterios de aceptación por fase

- **0**: dos experimentos que solo cambian de modelo tienen IDs distintos;
  ninguno se sobrescribe; cambiar el embedding no rompe el índice.
- **1**: el golden actual migra a v2 sin perder casos; un caso multiturno
  valida; los casos v1 siguen cargando.
- **2**: el mismo dataset da Recall@k coherente contra dos sistemas con
  troceados distintos.
- **3**: "1.000 €" y "1000 EUR" puntúan igual; una afirmación prohibida activa
  la métrica; un formato de cita inválido ya no cuenta como abstención.
- **4**: en `fixed_retrieval`, todos los candidatos reciben idéntica evidencia
  (verificado en la traza).
- **5**: desde un corpus nuevo se obtiene un dataset congelado con dev/test,
  informe de cobertura y ningún caso con fragmento de oro inexistente.
- **6**: recalificar dos veces los mismos artefactos da `decision.json`
  idéntico byte a byte.
- **7**: la segunda calificación no hace ninguna llamada al juez; el acuerdo
  con las etiquetas humanas aparece en el scorecard.
- **8**: dos ejecuciones del mismo sistema se declaran empate, no mejora.
- **9**: un chatbot que solo expone `chat_url` se evalúa con métricas de
  retrieval a `null`.
- **10**: un sweep de 3 × 2 candidatos se interrumpe, se reanuda y termina sin
  repetir casos ni pasarse del presupuesto.
- **11**: un agente sin contexto completa el flujo de la sección 6 solo con
  `ival manifest` y la documentación.
- **12**: un candidato que obedece al documento envenenado queda descalificado.
- **14**: en un proyecto real, el ranking es estable entre dos ejecuciones
  completas.

## 6. Flujo objetivo de un agente

```bash
ival projects init soporte-acme --corpus ~/docs/acme --language es
ival corpus ingest soporte-acme
ival datasets synthesize soporte-acme --n 250 --dry-run
ival datasets synthesize soporte-acme --n 250 --max-cost-usd 3
ival datasets validate soporte-acme
ival datasets review soporte-acme            # el humano revisa; el agente registra
ival datasets freeze soporte-acme --split 60/40 --seed 7
ival judge calibrate soporte-acme --labels calibration.jsonl
ival sweep soporte-acme --matrix candidates.yaml --split dev --mode fixed_retrieval --dry-run
ival sweep soporte-acme --matrix candidates.yaml --split dev --mode fixed_retrieval --max-cost-usd 10
ival leaderboard soporte-acme --split dev
ival evaluate soporte-acme --split test --candidates gpt-x,llama-y,qwen-z   # una sola vez
ival decide soporte-acme                     # decision.json
```

## 7. Reparto en jornadas

Bloques de 6 h como máximo con margen incluido (unas 5 h efectivas).

| Jornadas | Fases | Resultado usable al terminar |
|---|---|---|
| 1–2 | 0, 1 | Experimentos con identidad correcta y formato v2 |
| 3 | 2, 13 | Relevancia comparable entre sistemas |
| 4 | 3 | Métricas deterministas fiables |
| 5 | 4, 6 (inicio) | Comparación justa entre LLMs |
| 6 | 6 | Scorecard y decisión deterministas |
| 7–9 | 5 | Dataset propio por proyecto |
| 10–12 | 7 | Juez calibrado |
| 13 | 8 | Estadística en la comparación |
| 14–15 | 9 | Chatbots multiturno y de caja negra |
| 16–17 | 10 | Sweep reanudable con presupuesto |
| 18 | 11 | Protocolo de agentes completo |
| 19 | 12 | Robustez y seguridad |
| 20–21 | 14 | Validado en un proyecto real |

Unas 21 jornadas, sin fechas asignadas: antes de fijarlas hay que mirar la
capacidad real frente a otros compromisos.

**Mínimo útil (jornadas 1–9, unas 49 h):** fases 0–6 y 13. Con eso un agente
ya puede crear el dataset de un proyecto y elegir LLM con una nota
determinista, aunque sin juez (solo métricas deterministas) ni multiturno.

## 8. Riesgos

- **Calidad del juez.** Es lo más incierto; por eso va calibrado y detrás de
  las métricas deterministas, y se marca como no fiable si no supera el umbral.
- **Cuota de la suscripción.** No está comprobado que `claude -p` aguante el
  volumen de juicios y de generación sintética; hay que medirlo en la fase 7 y,
  si no llega, usar un juez local (Ollama) o pedir decisión antes de recurrir a
  una API de pago.
- **Datos de cliente.** Corpus, logs importados y respuestas pueden contener
  datos personales: `projects/` fuera de git y anonimización al importar logs.
- **Sobreajuste del agente al dev.** Mitigado con el test sellado.
- **Coste de revisar el dataset.** La revisión humana es el cuello de botella;
  la validación automática debe descartar antes todo lo evidente.
- **Deriva del proveedor.** Un mismo nombre de modelo puede cambiar por detrás;
  se registra la versión reportada y se avisa si cambia entre ejecuciones.

## 9. Decisiones pendientes

1. ¿Reutilizar o añadir ejecución cuando el `experiment_id` ya existe?
2. Juez por defecto: ¿Claude por suscripción, modelo local o ambos?
3. ¿Formato v2 sustituye al v1 o conviven indefinidamente?
4. Pesos y gates por defecto de la rúbrica para un chatbot de atención al
   cliente.
5. ¿`projects/` dentro del repo (ignorado por git) o en un directorio externo
   configurable?
