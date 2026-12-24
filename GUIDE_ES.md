# Guía Paso a Paso: Limpieza y Post-Proceso de Avatares VRM 1.0

> Procedimiento técnico secuencial (**v3.0**) para limpiar topología, pesos de rig, articulaciones distales, costuras UV, tono de piel multi-material, costuras laterales y física SpringBone en avatares VRM 1.0 generados con **Charakuru**, **Tripo Smart Mesh**, **Meshy**, **Mixamo**, **VRoid** o **Blender**.

---

## Novedad de la versión 3.0: medir y después decidir

```bash
pip install -r requirements.txt
npm install
python cleanup.py ruta/avatar.vrm --blender ruta/a/blender
```

Deja en `out/<nombre>/` los avatares corregidos, `SUMMARY.md` con las medidas e imágenes de antes y después. El original no cambia. Sin Blender: `--no-blender`.

La **receta medida** (`scripts/recipe/`) dobla la malla en 15 poses, prueba varios arreglos por zona y conserva uno solo si la malla se estira menos. Después compara dos rutas, y recomienda la segunda solo si reduce los defectos a la mitad:

1. la receta sobre el archivo original;
2. los pasos de Blender de esta guía y luego la receta.

Los pasos 2–12 ayudan mucho a un avatar con auto-rig, pero **empeoran uno que ya se dobla bien** (por ejemplo, de VRoid). Por eso ya no se aplican a ciegas. **Mira siempre las imágenes:** hay defectos que los números no ven.

El **Paso 5** (`crotch.enabled`) viene **apagado**: la receta resuelve mejor la cadera. Con él encendido, un avatar de VRoid pasó de 0 a 433 aristas estiradas al sentarse.

| Problema | Opción |
|---|---|
| La garganta atraviesa un cuello alto | `--tuck-throat` |
| Muesca oscura en el borde de un cuello alto | `--config` con `{"neck": {"extEnabled": false}}` |
| Armadura: sin rebote | `--rigid breasts glutes` |
| Ropa en mallas separadas | Unirlas al cuerpo, o `--body-only` |
| Pliegue feo al sentarse, con piel o calzas continuas | `--elastic-hips`, y mirar sentado por detrás |

Acepta VRM 1.0 en T-pose. Los nombres de huesos y mallas dan igual y se conservan. Si no puede con un archivo, dice por qué.

El resto de esta guía explica los pasos de Blender uno por uno.

---

## Mapa Secuencial del Pipeline

Ejecutar los pasos en **este orden exacto** evita doble transformación, grietas en costuras y fugas de pesos:

```text
Paso 0  → Pre-Flight & Respaldo Inmutable
Paso 1  → Inspección Anatómica Automática (inspect)
Paso 2  → Limpieza Topológica de Body (Soldado UV 0.25 mm + Poda micro-shards)
Paso 3  → Axilas, Hombros y Purga Activa de Bleed en Busto y Cuello
Paso 4  → Cintura y Columna Continuas C² (hips ↔ spine ↔ chest ↔ upperChest)
Paso 5  → Pliegue Inguinal en V, Ancla Púbica y Separación Estricta de Muslos
Paso 6  → Base Radial del Cuello + Armonización 3D entre Shells + Guardias Post-Armonización
Paso 7  → Pulido de Articulaciones Distales (Muñecas, Collar, Pies/Dedos, Horquilla) + Seam Lock
Paso 8  → Enderezado de Piernas en Rest Pose (condicional, tras pasos 2–7)
Paso 9  → Unión Cuello–Cabeza (4 anillos) y Tuck de Falda Head sincronizado con shape keys
Paso 10 → Emparejado de Piel CIE Lab Multi-Material + Reparación de Costuras Laterales
Paso 11 → Apoyo al Piso (minZ = 0.00000 m) y Escala Canónica + Colisionadores VRM 1.0
Paso 12 → Spring Bones de Pechos/Glúteos + Puente Elástico de Escote/Bikini
Paso 13 → Validación en 5 Puertas (40 chequeos estrictos + 8 poses + simulación física)
```

---

## Paso 0 — Reglas Inquebrantables (Pre-Flight)

1. **Blender 5.2+ (probado en 5.3.0) con VRM Add-on habilitado.** No pasar `--factory-startup` al correr `vrm_cleanup.py`, ya que deshabilita `vrm_addon_extension`.
2. **Fuente inmutable:** nunca ejecutes el pipeline dos veces sobre un archivo ya modificado. Conserva siempre una copia limpia original y lee siempre desde ahí.
3. **Topología de `Head` intocable:** nunca agregar ni eliminar vértices en la malla facial con shape keys (`Basis` + expresiones). Todo desplazamiento sobre `Head` (tuck de falda inferior o escala) aplica el mismo delta en espacio mundo sobre `Basis` y todos sus shape keys verificando `0` conflictos con vértices animados.
4. **Flujo Charakuru:** si el avatar viene de Charakuru, guarda tu fuente limpia como `work/postprocess_backup.blend`, escribe en `work/character.blend` y finaliza con `node scripts/rig.mjs finish <CHAR_ID>` comprobando `"expressionsKept": true` y `"warnings": []`.

---

## Paso 1 — Inspección Anatómica Automática (`inspect`)

```bash
blender -b --disable-autoexec --python-exit-code 1 \
  --python scripts/vrm_cleanup.py -- inspect \
  --input path/to/avatar.vrm --out-json out/inspect.json
```

Mide automáticamente estatura, ángulos frontales de piernas, ápices de busto/glúteos, altura exacta de la horquilla `crotchZ`, límites de cuello/mentón, saltos de peso iniciales (`> 0.50`) y cadenas SpringBone, emitiendo un bloque `defaults` listo para ajustar (`heightScale.enabled = false` por defecto).

---

## Paso 2 — Limpieza Topológica de `Body` (Fin al *Flaking / Descascarado*)

- **Causa:** los modelos segmentados suelen traer `Body` dividido en `14–24` piezas desconectadas en costuras UV (`0.00 mm`) más micro-fragmentos de `≤ 8` verts en la entrepierna. En zancadas amplias (`RUN`), las capas divergen hasta `40+ mm` y se atraviesan entre sí.
- **Solución (solo sobre `Body`, nunca `Head`):**
  1. Soldar primero los vértices duplicados de costuras UV (`remove_doubles` a `0.25 mm`, `f.smooth = True`). En Blender los UVs viven en los loops (`BMLoop`), conservando el 100% de las islas UV y materiales mientras se unifican normales y continuidad de malla.
  2. Podar después micro-fragmentos realmente desconectados (`≤ 8` verts).

---

## Paso 3 — Axilas, Hombros y Purga Activa de Bleed en Busto y Cuello

- **Causa:** el `BVHTree.find_nearest` de los auto-rigs pinta `shoulder.L/R` (`0.35–0.65`) sobre el busto superior/lateral y subiendo por el cuello. Si un *bust guard* solo omite esos vértices, hereda el bleed intacto.
- **Solución:**
  1. Purgar `head`/`neck` fuera de `|x| > 0.085 * hScale`.
  2. **Transferir activamente** cualquier peso de `shoulder.L/R` y `upper_arm.L/R` dentro de las máscaras 3D del busto frontal y del cilindro del cuello hacia `upperChest` / `neck`.
  3. Reemplazar la banda axilar con un campo 3D diagonal monótono (`diagSlope = 0.34`, `blendWidth = 0.115 * hScale`), acotando `shoulder` a la clavícula externa, deltoides y pliegue axilar superior.
  4. Suavizar `6` pasadas por grafo re-aplicando la exclusión de busto y cuello en cada pasada.

---

## Paso 4 — Cintura y Columna Continuas `C²`

- Redistribuir el presupuesto espinal `S = hips + spine + chest + upperChest` mediante partición `smootherstep` de bandas solapadas (`bandWidth ≈ 0.17 * hScale`) iniciando sobre la pretina, más `4` pasadas suaves en cintura.
- Resultado: `0` saltos bruscos de cintura y contratorsión fluida a `-30°`.

---

## Paso 5 — Pliegue Inguinal en V, Ancla Púbica y Separación Estricta de Muslos

> Apagado por defecto desde la 3.0. Se activa con `"crotch": {"enabled": true}`.

- **Problema resuelto:** un corte pélvico horizontal plano retuerce la entrepierna y las prendas bajas al caminar, envía peso `upper_leg` al abdomen bajo y (cuando existe una zona muerta central `±8 mm`) sangra peso de una pierna al muslo interno opuesto.
- **Solución:**
  1. **Campo `C²` en V anatómica:** la línea bisagra nace baja en el pubis central (`crotch_z - 0.8 cm`) y asciende diagonalmente (`+7.6 cm`) hacia la cadera lateral, con ancho de banda progresivo (`2.6 cm` en pubis frontal → `5.8 cm` / `11.6 cm` totales en el pliegue lateral para flexión alta de pierna sin cortes violentos).
  2. **Ancla pélvica frontal (`_pelvic_front_anchor`):** mantiene el triángulo púbico (`|x| < 5.6 cm`), la parte baja del abdomen y tiras/adornos de cadera `100%` anclados a `hips`.
  3. **Separación estricta de muslos bajo `crotch_z - 4 mm`:** cero zona muerta central (`x ≥ 0 → 100% upper_leg.L`, `x < 0 → 100% upper_leg.R`) y prohibición de aristas cruzando `x = 0` por debajo de la entrepierna.
  4. Suavizado acoplado en la banda inguinal (`6` pasadas respetando `x = 0` y el ancla frontal).

---

## Paso 6 — Base Radial del Cuello, Armonización 3D entre Shells y Guardias Post-Armonización

1. **Base del cuello con mezcla radial `C²` (`cleanShoulderWeights`):** transición radial suave `upperChest → neck → head` sin escalón rectangular en el trapecio.
2. **Armonización espacial 3D topológica (`> 2` saltos de arista, radio `22 mm`, `7` pasadas):** bloquea solapas superpuestas en pelvis↔muslos, codos, rodillas y axilas, excluyendo dedos de manos/pies y cruce entre piernas.
3. **Re-aplicación obligatoria de guardias post-armonización:**
   - `neck`/`head` = `0` fuera del cuello (`|x| > 0.088`) o debajo del collar (`z < neck.z - 0.055`).
   - `shoulder`/`upper_arm` = `0` dentro del cilindro del cuello.
   - `upper_leg.L/R` = `0` sobre la cresta pélvica (`z > hips.z + 0.045`), separación estricta `x = 0` bajo `crotch_z - 4 mm` y re-anclaje púbico frontal.
   - `hips` = `0` sobre `chest.z` y caída limpia a `0` antes del eje libre del muslo (`z_floor_lo = crotch_z - 2.3 cm` frente / `-4.0 cm` atrás).

---

## Paso 7 — Pulido de Articulaciones Distales y Bloqueo de Costuras

1. **Muñecas (`lower_arm ↔ hand`):** rampa `C²` continua de `~5.2 cm` a lo largo del eje del antebrazo + `3` pasadas suaves preservando `100%` los pesos de dedos y purgando bleed de mano en el antebrazo.
2. **Collar del cuello (`upperChest ↔ neck`):** `3` pasadas suaves con guardia lateral (`|x| > 8.6 cm`) y purga de hombros en el cilindro del cuello.
3. **Pies y empeine (`foot ↔ toes`):** talón `100%` rígido en `foot`, transición `C²` de `~7.8 cm` en el antepié a lo largo del eje real del pie con máscara vertical anti-empeine (`0` bleed de dedos en talón ni tobillo).
4. **Horquilla interna de la entrepierna (`crotch fork`):** `3` pasadas acopladas respetando la barrera `x = 0`, el ancla púbica y el corte inferior de `hips`.
5. **Bloqueo de costuras coincidentes (`2 mm`)** + normalización estricta (`≤ 4` influencias, suma `= 1.0`).

---

## Paso 8 — Enderezado de Piernas en Rest Pose (Condicional)

Ejecutar siempre **después** de los Pasos 2–7. Solo activar si la inspección frontal detecta piernas arqueadas (`|upper| > 2.8°` o `|lower| > 3.5°`): rotar `upper_leg` hacia adentro, compensar `lower_leg` hacia afuera y contrarrotar `foot` para suelas planas; aplicar `Armature` únicamente en `Body` (`0` shape keys) y ejecutar `Apply Pose as Rest Pose` verificando error `< 0.0001 mm`.

---

## Paso 9 — Unión Cuello–Cabeza

- **Extensión de 4 anillos (`27 mm`):** elimina la tapa plana superior del cuello de `Body` y extruye 4 anillos suaves dentro de la base del cráneo con pesos progresivos `neck → head` y UVs continuos.
- **Tuck de falda inferior de `Head` (opcional, `6–16 mm`):** si al girar la cabeza `+40°` sin pelo asoma geometría interna bajo el mentón, retrae los vértices no animados (`max_anim < 1e-4`) aplicando el mismo delta en espacio mundo a `Basis` y todos los shape keys.

---

## Paso 10 — Emparejado de Piel CIE Lab Multi-Material + Reparación de Costuras Laterales

1. **Emparejado CIE Lab anti-rubor multi-material:** muestrea rostro/frente/mandíbula de `Head` **descartando el 45% superior del eje `a*`** (anti-blush) y aplica el ajuste automáticamente sobre **todos los materiales de piel de `Body`** (`upper_body`, `lower_body`, etc.), protegiendo telas, ropa y metales mediante compuerta suave de saturación + distancia `ab` + luminosidad `L*`.
2. **Reparación automática de costuras laterales (`repairSideSeams: true`):** detecta triángulos de proyección rasante en los flancos (`θ ≈ 75°–115°`) y armoniza la costura vertical frente/espalda con desenfoque separable en NumPy puro (sin dependencia de `PIL`) + micro-grano anti-banding + dilatación UV (`4 px`) + `pack()`.
3. Revisar siempre perfiles laterales en modo **Unlit**.

---

## Paso 11 — Apoyo en Piso (`minZ = 0.00000 m`) y Escala Canónica Opcional

- Por defecto `heightScale.enabled = false` (conserva la altura original exacta y solo alinea `minZ = 0.00000 m`).
- Si se activa, escala proporcionalmente Armature, `Body`, `Hair`, todos los shape keys de `Head`, auxiliares y **todos los colisionadores VRM 1.0** (`offset`, `tail`, `radius`).

---

## Paso 12 — Spring Bones Elásticos (Pechos/Glúteos) + Puente Elástico de Escote

- **Física calibrada en `@pixiv/three-vrm`:**
  - **Perfil estándar (`plateau 0.24`):** Pechos `stiffness = 1.25`, `dragForce = 0.14`, `gravityPower = 0.07`, `peakWeight = 0.90`; Glúteos `stiffness = 1.55`, `dragForce = 0.16`, `gravityPower = 0.06`, `peakWeight = 0.86`.
  - **Perfil volumen completo / busto grande (`plateau 0.50`):** palanca profunda (`~125 mm`), `peakWeight = 0.96`, `stiffness = 0.82`, `dragForce = 0.095`, `gravityPower = 0.085` con contorno anatómico costal automático (`m_x · m_y`) para mover toda la masa sin deformar las costillas.
- `2` pasadas de suavizado solo en el contorno externo de los elipsoides.
- **Puente elástico de escote / tira central de bikini (automático):** si una tira flotante cruza el aire frente al esternón entre ambos pechos, muestrea el peso real de la copa adyacente y aplica interpolación lineal `Breast_R ↔ Breast_L` (`[-2.15 cm, +2.15 cm] * hScale`) para que se estire recta y tensa sin doblarse en `^`/`W` durante rebotes simétricos o asimétricos (y sin afectar la piel del esternón).
- `lock_coincident_seams(2 mm)` final + normalización estricta + registro en `spring_bone1` preservando las cadenas de pelo/faldones existentes.

---

## Paso 13 — Validación en 5 Puertas

1. **Integridad:** `over4 = 0`, `badNorm = 0`, `minZ = 0.00000 m`, `Head` sin cambios de topología ni shape keys.
2. **Auditoría estricta de 40 chequeos (`scripts/audit_weights.py --strict --heatmaps`):** `0` fugas en busto, cuello, muslo opuesto, `hips_on_upper_thigh`, cintura y canales SpringBone (`Breast_L/R` con margen `2.2 cm` para puente elástico).
3. **Inspección interactiva hueso a hueso en visor WebGL:** confirmar mapas de calor en `WALK`/`RUN` sobre `hips`, `upper_leg.L/R`, `shoulder.L/R`, `Breast_L/R`, `hand` y `toes`.
4. **8 poses diagnósticas (`scripts/vrm_cleanup.py -- validate`) + vista Unlit:** axilas `-70°` (frente/espalda), cintura `-30°`, zancada, giro de cuello `+40°` sin pelo, hairline 3/4, flanco lateral y glúteos.
5. **Simulación física (`node scripts/sim_springs.mjs`):** confirmar rebote elástico vivo (`~24°–34°` en trote/salto), 3–4 oscilaciones amortiguadas y caída estática controlada.
