# Guía Paso a Paso: Limpieza y Post-Proceso de Avatares VRM 1.0

> Procedimiento técnico completo (v2.1) para limpiar mallas, pesos de rig, costuras UV, tono de piel y física SpringBone en avatares VRM 1.0 generados con **Charakuru**, **Tripo Smart Mesh**, **Meshy**, **Mixamo** o **Blender**.

---

## 0. Reglas Inquebrantables (Pre-Flight)

1. **Blender 5.2+ (probado en 5.3.0) con VRM Add-on habilitado.** No pasar `--factory-startup` al correr `vrm_cleanup.py`, ya que deshabilita `vrm_addon_extension`.
2. **Fuente inmutable:** nunca ejecutes el pipeline dos veces sobre un archivo ya modificado. Guarda siempre un respaldo limpio (en Charakuru: `work/postprocess_backup.blend`) y lee siempre desde ahí.
3. **Topología de `Head` intocable:** nunca agregar ni eliminar vértices en la malla facial con shape keys (`Basis` + expresiones). Todo ajuste sobre `Head` (tuck de falda inferior o escala) aplica el mismo delta en espacio mundo sobre `Basis` y todos sus shape keys verificando `0` conflictos con vértices animados.
4. **Flujo Charakuru:** si el avatar viene de Charakuru, escribe en `work/character.blend` y finaliza siempre con `node scripts/rig.mjs finish <CHAR_ID>` comprobando `"expressionsKept": true` y `"warnings": []`.

---

## Paso 1 — Limpieza Topológica de `Body` (Fin al *Flaking / Descascarado* en `RUN`)

- **Causa:** los modelos segmentados suelen traer `Body` dividido en `15–24` piezas desconectadas en las costuras UV (`0.00 mm`) más micro-fragmentos de `3–5` verts en la entrepierna. En zancadas amplias (`RUN`), las capas se separan hasta `40+ mm` y se atraviesan entre sí.
- **Solución (`vrm_cleanup.py`):**
  1. Soldar primero los vértices duplicados de costuras UV (`remove_doubles` a `0.25 mm`, `f.smooth = True`). En Blender los UVs viven en los loops (`BMLoop`), por lo que el 100% de los UVs y materiales se conservan intactos mientras las islas UV de archivos `.vrm`/`.glb` se reúnen en una malla continua.
  2. Podar después micro-fragmentos realmente desconectados (`≤ 8` verts) únicamente en `Body`.

## Paso 2 — Axilas, Hombros y Purga Activa de Bleed en Busto y Cuello

- **Causa:** el `BVHTree.find_nearest` de los auto-rigs suele pintar `shoulder.L/R` (`0.35–0.65`) sobre la parte superior/lateral del busto y subiendo por el cuello. Si un *bust guard* solo se salta esos vértices, hereda el bleed intacto.
- **Solución:**
  1. Purgar `head`/`neck` fuera de `|x| > 0.085 * hScale`.
  2. **Transferir activamente** cualquier peso de `shoulder.L/R` y `upper_arm.L/R` dentro de las máscaras 3D del busto frontal y del cilindro del cuello hacia `upperChest` / `neck`.
  3. Reemplazar la banda axilar con un campo 3D diagonal monótono (`diagSlope = 0.34`), acotando `shoulder` a la clavícula externa, capucha deltoidea y pliegue axilar superior.
  4. Suavizar `6` pasadas por grafo re-aplicando la exclusión de busto y cuello en cada pasada.

## Paso 3 — Cintura y Columna Continuas `C²`

- Redistribuir el presupuesto espinal `S = hips + spine + chest + upperChest` con partición `smootherstep` de bandas solapadas (`bandWidth ≈ 0.17 * hScale`) iniciando justo sobre la pretina, + `4` pasadas suaves en cintura.
- Resultado: `0` saltos bruscos de cintura y torsión fluida a `-30°`.

## Paso 4 — Entrepierna, Armonización Topológica 3D y Guardias de Cero-Bleed

1. `18` iteraciones de suavizado acoplado en `(hips, upper_leg.L, upper_leg.R)` con guardia de línea media (`|x| > 0.008 * hScale`).
2. **Armonización espacial 3D topológica (`> 2` saltos de arista, radio `22 mm`, `7` pasadas):** bloquea cualquier borde/solapa restante en pelvis↔muslos, codos, rodillas y axilas, excluyendo estrictamente dedos de manos/pies y cruce entre piernas.
3. **Guardia anatómica post-armonización:**
   - `neck`/`head` = `0` fuera del cuello (`|x| > 0.088`) o debajo del collar (`z < neck.z - 0.055`).
   - `shoulder`/`upper_arm` = `0` dentro del cilindro del cuello.
   - `upper_leg.L/R` = `0` sobre la cresta pélvica (`z > hips.z + 0.045`, evita tirar del abdomen) y `0` en la pierna opuesta.
   - `hips` = `0` sobre `chest.z`.
4. **Bloqueo de costuras coincidentes (`2 mm`)** + normalización estricta (`≤ 4` influencias, suma `= 1.0`).

## Paso 5 — Enderezado de Piernas (Condicional)

Solo activar si el diagnóstico frontal muestra piernas arqueadas (`|upper| > 2.8°` o `|lower| > 3.5°`): rotar `upper_leg` hacia adentro, compensar `lower_leg` hacia afuera y contrarrotar `foot` para suelas planas; aplicar `Armature` únicamente en `Body` (0 shape keys) y ejecutar `Apply Pose as Rest Pose` verificando error `< 0.0001 mm`.

## Paso 6 — Unión Cuello–Cabeza

- **Extensión de 4 anillos (`27 mm`):** quita la tapa plana superior del cuello de `Body` y extruye 4 anillos suaves dentro de la base del cráneo con pesos progresivos `neck → head` y UVs continuos.
- **Tuck de falda inferior de `Head` (opcional, `6–16 mm`):** si al girar la cabeza `+40°` sin pelo asoma geometría interna bajo el mentón, retrae los vértices no animados (`max_anim < 1e-4`) aplicando el mismo delta en espacio mundo a `Basis` y todos los shape keys.

## Paso 7 — Emparejado de Piel CIE Lab Anti-Rubor + Revisión *Unlit*

- Muestrea frente, mandíbula y rostro de `Head`, **descartando el 45% superior del eje `a*`** para rechazar el rubor rosado (*blush*) de las mejillas y evitar teñir el torso de rosado.
- Aplica compuerta suave de saturación y distancia `ab` para proteger telas blancas/perladas, metales y adornos + micro-grano anti-banding + dilatación UV (`4 px`).
- Revisar siempre perfiles laterales en modo **Unlit** (`θ ≈ 75°–115°`).

## Paso 8 — Apoyo en Piso (`minZ = 0.00000 m`) y Escala Opcional

- Por defecto `heightScale.enabled = false` (conserva la altura original exacta y solo alinea `minZ = 0.00000 m`).
- Si se escala a una altura canónica, el motor escala en proporción Armature, mallas, todos los shape keys de `Head`, auxiliares y **todos los colisionadores VRM 1.0** (`offset`, `tail`, `radius`).

## Paso 9 — Spring Bones Elásticos (Pechos y Glúteos)

- Palanca interna profunda (`~92 mm` pechos, `~105 mm` glúteos), caída `smootherstep(0.24, 1.0, r)`, `peakWeight = 0.90 / 0.86`, `2` pasadas suaves solo en el contorno externo + `lock_coincident_seams(2 mm)`.
- Física calibrada en `@pixiv/three-vrm`:
  - **Pechos:** `stiffness = 1.25`, `dragForce = 0.14`, `gravityPower = 0.07`, `hitRadius = 0.024`.
  - **Glúteos:** `stiffness = 1.55`, `dragForce = 0.16`, `gravityPower = 0.06`, `hitRadius = 0.024`.

## Paso 10 — Validación en 4 Puertas

1. **Integridad:** `over4 = 0`, `badNorm = 0`, `minZ = 0.00000 m`, `Head` sin cambios de topología ni shape keys.
2. **Auditoría de bleed (`scripts/audit_weights.py --strict --heatmaps`):** `0` fugas en busto, cuello, línea media de piernas y cintura.
3. **8 poses diagnósticas (`scripts/vrm_cleanup.py -- validate`):** axilas `-70°` (frente/espalda), cintura `-30°`, zancada, giro de cuello `+40°` sin pelo, hairline 3/4, costado y espalda.
4. **Simulación física (`node scripts/sim_springs.mjs`):** verificar rebote elástico vivo (`~20°–30°` en salto/trote) y caída estática `< 5 mm`.
