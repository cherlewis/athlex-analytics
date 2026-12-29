import hashlib, json, os, re
from datetime import timedelta
from pathlib import Path
import fitdecode
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

st.set_page_config(page_title="Analizador Running", page_icon="🏃", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"]{background:#050d19}
[data-testid="stMetric"]{background:#0f1d30;border:1px solid #1f3049;border-radius:14px;padding:14px}
</style>""", unsafe_allow_html=True)

VERSION_APP = "29/12 · catálogo"  # visible en el menú
TIPOS = ["Z2 corto", "Z2 tirada larga", "Umbral"]
# Solo valores iniciales: todos se cambian en la pantalla Ajustes
DEFECTO = {"ritmo_z2_seg": 0, "ritmo_umbral_seg": 0, "fc_reposo": 50, "fc_max": 180, "fc_umbral": 155, "z2_min": 128, "z2_max": 142, "fc_max_valida": 190,
           "min_bloque": 5, "margen_umbral": 10, "min_larga": 55,
           "cal_z2": 10, "cal_serie": 2, "limite_deriva": 5.0,
           "temp_min": 5.0, "temp_max": 15.0, "pct_calor": 0.35, "pct_frio": 0.2}
ETIQUETAS = {
    "ritmo_z2_seg": "Ritmo objetivo Z2 (segundos por km; 6:30 = 390; 0 = sin definir)",
    "ritmo_umbral_seg": "Ritmo umbral (segundos por km; 4:30 = 270; 0 = sin definir)",
    "fc_reposo": "FC en reposo (ppm, para TRIMP)", "fc_max": "FC máxima (ppm, para TRIMP)",
    "fc_umbral": "FC umbral (ppm)", "z2_min": "Zona 2: mínimo (ppm)", "z2_max": "Zona 2: máximo (ppm)",
    "fc_max_valida": "Descartar FC por encima de (ppm)", "min_bloque": "Duración mínima de un bloque (min)",
    "margen_umbral": "Bloque de umbral: hasta N ppm bajo la FC umbral",
    "min_larga": "Tirada larga: bloque principal desde (min)",
    "cal_z2": "Calentamiento a ignorar en deriva Z2 (min)",
    "cal_serie": "Inicio de cada serie a ignorar en deriva (min)", "limite_deriva": "Aviso de deriva desde (%)",
    "temp_min": "Temperatura ideal: mínima (°C)", "temp_max": "Temperatura ideal: máxima (°C)",
    "pct_calor": "Corrección de ritmo por cada °C de calor (%)",
    "pct_frio": "Corrección de ritmo por cada °C de frío (%)"}

# ---------- Almacenamiento: Supabase si hay secretos; si no, carpeta local ----------
def secreto(clave):
    try:
        valor = st.secrets.get(clave)
    except Exception:
        valor = None
    return valor or os.getenv(clave)

URL = secreto("SUPABASE_URL")
KEY = secreto("SUPABASE_KEY") or secreto("SUPABASE_SERVICE_ROLE_KEY") or secreto("SUPABASE_API_KEY")
BUCKET = secreto("SUPABASE_BUCKET") or "FicherosEntrenamiento"

class Local:
    base = Path("datos")
    def leer(self, ruta):
        p = self.base / ruta
        return p.read_bytes() if p.exists() else None
    def guardar(self, ruta, data):
        p = self.base / ruta
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    def borrar(self, ruta):
        (self.base / ruta).unlink(missing_ok=True)
    def bajar(self, ruta):
        return self.leer(ruta)
    def borrar_varios(self, rutas):
        for r in rutas:
            (self.base / r).unlink(missing_ok=True)
    def mover(self, origen, destino):
        (self.base / origen).rename(self.base / destino)
    def listar(self, carpeta):
        return [p.name for p in (self.base / carpeta).glob("*") if p.is_file()]

class Nube:
    def borrar_varios(self, rutas):
        self.b.remove(rutas)
    def mover(self, origen, destino):
        self.b.move(origen, destino)
    def bajar(self, ruta):  # sin listar antes la carpeta: una petición menos
        try:
            return self.b.download(ruta)
        except Exception:
            return None
    def __init__(self):
        from supabase import create_client
        self.b = create_client(URL, KEY).storage.from_(BUCKET)
    def listar(self, carpeta):
        nombres = []
        while True:  # Supabase devuelve como mucho 1000 por petición
            tanda = self.b.list(carpeta, {"limit": 1000, "offset": len(nombres)})
            nombres += [o["name"] for o in tanda]
            if len(tanda) < 1000:
                return nombres
    def leer(self, ruta):
        carpeta, _, nombre = ruta.rpartition("/")
        if nombre not in self.listar(carpeta):
            return None
        return self.b.download(ruta)  # si falla, se detiene: no se sobrescribe nada
    def guardar(self, ruta, data):
        try:
            self.b.upload(ruta, data, {"upsert": "true", "cache-control": "0"})
        except Exception as e:
            st.error(f"Supabase no ha permitido guardar «{ruta}» en el bucket «{BUCKET}»: {e}")
            st.stop()
    def borrar(self, ruta):
        self.b.remove([ruta])

if secreto("APP_PASSWORD") and st.sidebar.text_input("Contraseña", type="password") != secreto("APP_PASSWORD"):
    st.stop()
if bool(URL) != bool(KEY):
    st.error("Falta SUPABASE_URL o SUPABASE_KEY en el .env o en los secretos.")
    st.stop()
@st.cache_resource
def abrir_almacen():  # una sola conexión, no una por cada clic
    return Nube() if URL else Local()

store = abrir_almacen()

def leer_json(ruta):
    b = store.leer(ruta)
    return json.loads(b) if b else {}

def guardar_json(ruta, obj):
    store.guardar(ruta, json.dumps(obj, ensure_ascii=False).encode())

try:
    indice = leer_json("index.json")
    cfg = {**DEFECTO, **leer_json("settings.json")}
except Exception as e:
    st.error(f"No puedo leer el almacenamiento: {e}")
    st.stop()

# ---------- Nombres de fichero en el bucket ----------
SIGLAS = {"Fuerza": "Fuerza", "Z2 corto": "Z2-corto", "Z2 tirada larga": "Z2-larga", "Umbral": "Umbral"}

def nombre_fichero(i, fecha, tipo, km):  # el id final evita que dos se llamen igual
    distancia = "" if tipo == "Fuerza" else f"_{km:.1f}km"
    return f"{fecha:%Y-%m-%d_%H%M}_{SIGLAS[tipo]}{distancia}_{i}.fit"

def ruta(i):
    return "fit/" + (indice.get(i, {}).get("fichero") or f"{i}.fit")

def pendiente_de_renombrar(s):
    return s.get("fichero") != nombre_fichero(s["id"], s["dt"], indice[s["id"]]["tipo"], s["km"])

def renombrar(s):
    i = s["id"]
    nuevo = nombre_fichero(i, s["dt"], indice[i]["tipo"], s["km"])
    if indice[i].get("fichero") == nuevo:
        return
    try:
        store.mover(ruta(i), f"fit/{nuevo}")
    except Exception as e:
        st.error(f"No se ha podido renombrar {ruta(i)}: {e}")
        st.stop()
    indice[i]["fichero"] = nuevo
    guardar_json("index.json", indice)

# ---------- Lectura y métricas ----------
class NoEsRunning(ValueError):
    pass

gym = []  # sesiones de fuerza, aparte para no mezclarlas con las métricas de carrera
no_running = set()  # ids ya guardados que no son de running
VERSION_RESUMEN = 10  # súbelo si cambias cómo se calculan las métricas

def parsear(data):
    rec, laps, ses = [], [], {}
    with fitdecode.FitReader(data) as fit:
        for f in fit:
            if isinstance(f, fitdecode.FitDataMessage) and f.name in ("record", "lap", "session"):
                d = {x.name: x.value for x in f.fields if x.value is not None}
                if f.name == "record": rec.append(d)
                elif f.name == "lap": laps.append(d)
                else: ses = d
    deporte = ses.get("sport")
    if deporte not in (None, "running"):
        raise NoEsRunning(f"No es running ({deporte})")
    df = pd.DataFrame(rec)
    if df.empty or "timestamp" not in df:
        raise ValueError("El fichero no contiene registros de actividad")
    for c in ["heart_rate", "speed", "enhanced_speed", "distance", "power", "cadence", "position_lat", "position_long", "temperature"]:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    df["v"] = df["enhanced_speed"].fillna(df["speed"])
    inicio = df["timestamp"].iloc[0]
    df["t"] = (df["timestamp"] - inicio).dt.total_seconds()
    vueltas = [{"ini": (l["start_time"] - inicio).total_seconds(),
                "dur": l.get("total_elapsed_time", 0),
                "km": l.get("total_distance", 0) / 1000} for l in laps if "start_time" in l]
    fecha = ses.get("start_time", inicio)
    df.attrs = {k: ses.get(k) for k in ("total_ascent", "total_calories", "total_timer_time", "total_elapsed_time")}
    return df, vueltas, pd.Timestamp(fecha).tz_convert("Europe/Madrid")

leer_fit = st.cache_data(show_spinner=False, max_entries=120)(parsear)  # solo para subidas

EJERCICIOS = {"crunch": "Abdominales", "squat": "Sentadilla", "lunge": "Zancada", "deadlift": "Peso muerto",
              "bench_press": "Press banca", "shoulder_press": "Press hombro", "row": "Remo", "curl": "Curl",
              "calf_raise": "Gemelos", "hip_raise": "Elevación de cadera", "plank": "Plancha", "core": "Core",
              "pull_up": "Dominadas", "push_up": "Flexiones", "leg_curl": "Curl femoral", "leg_raise": "Elevación de piernas",
              "hip_stability": "Estabilidad de cadera", "triceps_extension": "Tríceps", "flye": "Aperturas",
              "lateral_raise": "Elevación lateral", "total_body": "Cuerpo completo"}

# Catálogo "categoría:variante" -> nombre, generado del SDK FIT (va junto a app.py)
try:
    CATALOGO = json.loads((Path(__file__).parent / "ejercicios_fit.json").read_text(encoding="utf-8"))
except FileNotFoundError:
    CATALOGO = {}

def nombre_ejercicio(clave, propios):
    """Nombre escrito por ti; si no, el de la variante del reloj; si no, el grupo."""
    cat, _, sub = clave.partition(":")
    sub = int(sub) if sub.isdigit() else None
    if propios.get(clave):
        return propios[clave]
    if sub is not None and clave in CATALOGO:
        return CATALOGO[clave]
    base = EJERCICIOS.get(cat, cat.replace("_", " ").capitalize() if cat else "Otro ejercicio")
    return base if sub is None else f"{base} (variante {sub})"

def leer_fuerza(data):
    """Resumen de un .FIT de fuerza, o None si es otro deporte."""
    ses, series, fcs = {}, [], []
    with fitdecode.FitReader(data) as fit:
        for f in fit:
            if isinstance(f, fitdecode.FitDataMessage) and f.name in ("session", "set", "record"):
                d = {x.name: x.value for x in f.fields if x.value is not None}
                if f.name == "session": ses = d
                elif f.name == "set": series.append(d)
                elif d.get("heart_rate"): fcs.append(d["heart_rate"])
    if ses.get("sub_sport") != "strength_training" or "start_time" not in ses:
        return None
    ejercicios = {}
    for x in series:
        if x.get("set_type") != "active":
            continue
        primero = lambda v: next((c for c in v if c is not None), None) if isinstance(v, (tuple, list)) else v
        cat, sub = primero(x.get("category")), primero(x.get("category_subtype"))
        clave = f"{cat if isinstance(cat, str) else ''}:{'' if sub is None else sub}"
        ejercicios.setdefault(clave, []).append([x.get("repetitions"), x.get("weight"), x.get("duration")])
    fc = np.array(fcs, dtype=float)
    r = np.clip((fc - cfg["fc_reposo"]) / max(cfg["fc_max"] - cfg["fc_reposo"], 1), 0, 1)
    return {"fecha": pd.Timestamp(ses["start_time"]).tz_convert("Europe/Madrid").isoformat(),
            "min": ses.get("total_timer_time", len(fc)) / 60, "fc": float(fc.mean()) if len(fc) else None,
            "trimp": float((r * 0.64 * np.exp(1.92 * r)).sum() / 60),
            "kcal": ses.get("total_calories"), "ejercicios": ejercicios}

def limpiar(df):
    df = df.copy()
    hr = df["heart_rate"].where(df["heart_rate"].between(35, cfg["fc_max_valida"]))
    df["fc"] = hr.interpolate(limit=30).rolling(5, center=True, min_periods=1).median()
    return df

def tramo(df, v):
    return df[(df.t >= v["ini"]) & (df.t < v["ini"] + v["dur"])]

def bloques_auto(df, vueltas):
    largas = [i for i, v in enumerate(vueltas) if v["dur"] >= cfg["min_bloque"] * 60]
    duras = [i for i in largas if tramo(df, vueltas[i]).fc.mean() >= cfg["fc_umbral"] - cfg["margen_umbral"]]
    if len(duras) >= 2:
        return duras, "Umbral"
    if not vueltas:
        return [], "Z2 corto"
    mayor = max(v["dur"] for v in vueltas)
    principal = [i for i, v in enumerate(vueltas) if v["dur"] >= mayor / 2]
    return principal, "Z2 tirada larga" if mayor >= cfg["min_larga"] * 60 else "Z2 corto"

def estructura(vueltas, trabajo, tipo):
    """Describe el entrenamiento por sus bloques: «3×15′», «4×2 km» o «50′»."""
    bloques = [vueltas[i] for i in trabajo if i < len(vueltas)]
    if not bloques:
        return "sin bloques"
    if tipo != "Umbral":  # rodajes: tiempo total redondeado a 5 min, para que se agrupen
        return f"{max(5, 5 * round(sum(v['dur'] for v in bloques) / 300))}′"
    km = [round(v["km"], 1) for v in bloques]
    if all(k > 0 and abs(k * 2 - round(k * 2)) < 0.05 for k in km):  # series por distancia
        medidas = [f"{k:g} km" for k in km]
    else:
        medidas = [f"{round(v['dur'] / 60)}′" for v in bloques]
    grupos = []
    for x in medidas:
        if grupos and grupos[-1][0] == x:
            grupos[-1][1] += 1
        else:
            grupos.append([x, 1])
    return " + ".join(f"{n}×{x}" for x, n in grupos)

def ef(x):
    x = x.dropna(subset=["v", "fc"])
    return x.v.mean() * 60 / x.fc.mean() if len(x) else np.nan

def deriva(x, minimo=600):
    x = x.dropna(subset=["v", "fc"])
    if len(x) < minimo: return np.nan  # muestras insuficientes (1 por segundo)
    m = len(x) // 2
    return (ef(x.iloc[:m]) - ef(x.iloc[m:])) / ef(x.iloc[:m]) * 100

def ajuste_temp(t):
    """% de ritmo que se estima perdido por calor o frío."""
    if pd.isna(t): return 0.0
    return max(t - cfg["temp_max"], 0) * cfg["pct_calor"] + max(cfg["temp_min"] - t, 0) * cfg["pct_frio"]

def metricas(df, vueltas, trabajo, tipo, temp_manual=None):
    partes = [tramo(df, vueltas[i]) for i in trabajo if i < len(vueltas)] or [df]
    partes = [p[p.v > 0.5] for p in partes]
    blk = pd.concat(partes)
    if tipo == "Umbral":
        # series desde 10 min: se descuenta el inicio ignorado y 10 s de margen
        minimo = 590 - cfg["cal_serie"] * 60
        d = [deriva(p[p.t >= p.t.min() + cfg["cal_serie"] * 60], minimo) for p in partes]
        d = [x for x in d if pd.notna(x)]
        der = float(np.mean(d)) if d else np.nan
    else:
        base = blk[blk.t >= cfg["cal_z2"] * 60] if blk.t.min() < 60 else blk
        der = deriva(base)
    fc = blk.fc.dropna()
    temp = temp_manual if temp_manual is not None else blk.temperature.mean()
    factor = 1 + ajuste_temp(temp) / 100
    return {"temp": temp, "ajuste": ajuste_temp(temp),
            "ritmo_corr": 1000 / blk.v.mean() / 60 / factor, "ef_corr": ef(blk) * factor,
            "ritmo": 1000 / blk.v.mean() / 60, "fc": fc.mean(), "potencia": blk.power.mean(),
            "cadencia": blk.cadence.mean() * 2, "ef": ef(blk), "deriva": der,
            "en_z2": fc.between(cfg["z2_min"], cfg["z2_max"]).mean() * 100,
            "min": len(blk) / 60}

def zonas(df):
    """Segundos de toda la sesión en suave, medio e intenso (1 registro por segundo)."""
    fc = df.fc.dropna()
    corte = max(cfg["z2_max"], cfg["fc_umbral"] - cfg["margen_umbral"] - 1)
    return [int((fc <= cfg["z2_max"]).sum()), int(((fc > cfg["z2_max"]) & (fc <= corte)).sum()),
            int((fc > corte).sum())]

def analisis_series(df, vueltas, trabajo):
    """Una fila por serie, con la bajada de FC en el primer minuto de recuperación."""
    bloques = [vueltas[k] for k in trabajo if k < len(vueltas)]
    filas = []
    for n, l in enumerate(bloques):
        x = tramo(df, l)
        x = x[x.v > 0.5]
        fin = l["ini"] + l["dur"]
        siguiente = bloques[n + 1]["ini"] if n + 1 < len(bloques) else np.inf
        baja = np.nan
        if siguiente >= fin + 65:  # hay al menos un minuto antes de la siguiente serie
            baja = (df[(df.t >= fin - 10) & (df.t < fin)].fc.mean()
                    - df[(df.t >= fin + 55) & (df.t < fin + 65)].fc.mean())
        filas.append({"ritmo": 1000 / x.v.mean() / 60, "fc": x.fc.mean(), "fc_max": x.fc.max(),
                      "potencia": x.power.mean(), "ef": ef(x), "baja": baja})
    return pd.DataFrame(filas)

def parciales_km(df):
    """(ritmo, FC) de cada kilómetro, calculados con la distancia registrada."""
    x = df.dropna(subset=["distance"])
    anterior, filas = 0.0, []
    x = x.assign(distance=x.distance - x.distance.iloc[0]) if len(x) else x  # desde el inicio de la fase
    for _, g in x.groupby((x.distance // 1000).astype(int)):
        metros = g.distance.iloc[-1] - anterior
        anterior = g.distance.iloc[-1]
        if metros >= 50:  # un resto muy corto no da un ritmo fiable
            filas.append((len(g) / 60 / (metros / 1000), g.fc.mean(), len(g) / 60))  # 1 registro por segundo
    return filas

def totales(df, vueltas, trabajo, tipo):
    """Datos de la sesión entera para la tarjeta del listado (1 registro por segundo)."""
    r = ((df.fc.dropna() - cfg["fc_reposo"]) / max(cfg["fc_max"] - cfg["fc_reposo"], 1)).clip(0, 1)
    num_o_nada = lambda x: None if pd.isna(x) else float(x)
    bloques = [vueltas[k] for k in trabajo if k < len(vueltas)]  # sin calentamiento ni vuelta a la calma
    fases = [tramo(df, v) for v in bloques] or [df]
    fase = pd.concat(fases)
    metros = sum(x.distance.max() - x.distance.min() for x in fases if x.distance.notna().any())
    if tipo == "Umbral":  # una vuelta por serie
        parciales = [(v["dur"] / 60 / v["km"], tramo(df, v).fc.mean()) for v in bloques if v["km"] >= 0.05]
    else:
        parciales = [p for x in fases for p in parciales_km(x)]
    return {"min": len(df) / 60, "fc": num_o_nada(df.fc.mean()), "w": num_o_nada(df.power.mean()),
            "trimp": float((r * 0.64 * np.exp(1.92 * r)).sum() / 60),  # fórmula de Banister
            "trab_min": len(fase) / 60, "trab_km": float(metros / 1000),
            "trab_fc": num_o_nada(fase.fc.mean()), "trab_w": num_o_nada(fase.power.mean()),
            "parciales": [float(x[0]) for x in parciales],
            "parciales_fc": [num_o_nada(x[1]) for x in parciales]}

def ritmo(x):
    if pd.isna(x) or not np.isfinite(x): return "–"
    s = round(x * 60)
    return f"{s // 60}:{s % 60:02d}"

def mmss(x):
    """Minutos decimales a mm:ss (admite negativos, al alinear sesiones)."""
    if pd.isna(x): return "–"
    return ("-" if x * 60 <= -0.5 else "") + ritmo(abs(x))

def eje_ritmo(fig, minimo, maximo):
    """Marcas del eje vertical como m:ss en lugar de decimales."""
    if pd.isna(minimo) or pd.isna(maximo): return
    paso = 0.25 if maximo - minimo <= 2 else 0.5 if maximo - minimo <= 5 else 1.0
    marcas = np.arange(np.floor(minimo / paso) * paso, maximo + paso, paso)
    fig.update_yaxes(tickvals=marcas, ticktext=[ritmo(v) for v in marcas])

def num(x, fmt="{:.0f}"):
    return "–" if pd.isna(x) else fmt.format(x)

@st.cache_resource(show_spinner=False, max_entries=20)
def detalle(i, fc_max):
    """Descarga y lee un .FIT completo. Solo para las sesiones que se abren."""
    data = store.bajar(ruta(i))
    if data is None:
        raise FileNotFoundError(f"No se ha podido descargar {ruta(i)}")
    df, vueltas, fecha = parsear(data)
    return {"df": limpiar(df), "vueltas": vueltas, "fecha": fecha}

def firma(e):
    """Cambia cuando hay que recalcular el resumen de una sesión."""
    partes = [VERSION_RESUMEN, {k: v for k, v in cfg.items() if not k.startswith("ritmo_")}, {k: v for k, v in e.items() if k not in ("nombre", "fichero", "rpe", "sensacion", "notas", "nombres_ej")}]
    return hashlib.sha1(json.dumps(partes, sort_keys=True).encode()).hexdigest()[:12]

def calcular(i):
    e = indice[i]
    try:
        d = detalle(i, cfg["fc_max_valida"])
    except NoEsRunning:
        f = leer_fuerza(store.bajar(ruta(i)))
        return {"firma": firma(e), "fuerza": f} if f else {"firma": firma(e), "no_running": True}
    except Exception as err:
        st.error(f"{e['nombre']}: {err}")
        return None
    df, vueltas = d["df"], d["vueltas"]
    trabajo = e["trabajo"] if e.get("trabajo") is not None else bloques_auto(df, vueltas)[0]
    m = metricas(df, vueltas, trabajo, e["tipo"], e.get("temp"))
    return {"firma": firma(e), "fecha": d["fecha"].isoformat(), "km": float(df.distance.max() / 1000),
            "trabajo_ids": [int(k) for k in trabajo],
            "estructura": estructura(vueltas, trabajo, e["tipo"]), "zonas": zonas(df), "total": totales(df, vueltas, trabajo, e["tipo"]), "m": {k: float(v) for k, v in m.items()}}

def todas():
    try:
        resumen = leer_json("resumen.json")
    except Exception:
        resumen = {}
    faltan = [i for i in indice if resumen.get(i, {}).get("firma") != firma(indice[i])]
    if faltan:
        barra = st.progress(0.0)
        for n, i in enumerate(faltan, 1):
            r = calcular(i)
            if r:
                resumen[i] = r
            barra.progress(n / len(faltan), text=f"Preparando entrenamientos: {n} de {len(faltan)} (solo la primera vez)")
            if n % 10 == 0 or n == len(faltan):
                guardar_json("resumen.json", resumen)
        barra.empty()
    lista = []
    for i, e in indice.items():
        r = resumen.get(i)
        if not r:
            continue
        if r.get("no_running"):
            no_running.add(i)
            continue
        if r.get("fuerza"):
            f = r["fuerza"]
            gym.append({"id": i, **e, "tipo": "Fuerza", "km": 0, "total": f,
                        "dt": pd.Timestamp(f["fecha"]).tz_convert("Europe/Madrid")})
            continue
        lista.append({"id": i, **e, "km": r["km"], "m": r["m"], "trabajo_ids": r["trabajo_ids"],
                      "estructura": r["estructura"], "zonas": r["zonas"], "total": r["total"],
                      "dt": pd.Timestamp(r["fecha"]).tz_convert("Europe/Madrid")})
    return sorted(lista, key=lambda x: x["dt"], reverse=True)

def completa(s):
    return {**s, **detalle(s["id"], cfg["fc_max_valida"])}

def etiqueta(s):
    nombre = re.sub(r"[\s_-]*\d{8,}.*$", "", s["nombre"])  # quita los números de COROS
    partes = [f"{s['dt']:%d/%m/%Y %H:%M}", s["tipo"], s["estructura"], f"{s['km']:.1f} km", nombre]
    if nombre == s["tipo"]:
        partes.pop()
    return " · ".join(x for x in partes if x)

DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
SENSACIONES = ["–", "🔥 Genial", "🙂 Bien", "😐 Normal", "😓 Mal"]

def lunes(s):
    return s["dt"].date() - timedelta(days=s["dt"].weekday())

def zona_fc(fc):
    corte = max(cfg["z2_max"], cfg["fc_umbral"] - cfg["margen_umbral"] - 1)
    if not fc or pd.isna(fc): return "⚪", "Sin FC"
    if fc < cfg["z2_min"]: return "🔵", "Z1 Recuperación"
    if fc <= cfg["z2_max"]: return "🟢", "Z2 Suave"
    return ("🟠", "Z3 Moderado") if fc <= corte else ("🔴", "Umbral o más")

def rejilla(datos):
    """Tarjetas de 3 en 3: (título, valor, nota)."""
    for n in range(0, len(datos), 3):
        for col, (titulo, valor, nota) in zip(st.columns(3), datos[n:n + 3]):
            col.metric(titulo, valor)
            if nota:
                col.caption(nota)

def pestana_sesion(s):
    df, t, extra = s["df"], s["total"], s["df"].attrs
    km, minutos = s["km"], (extra.get("total_timer_time") or len(df)) / 60
    st.subheader("Rendimiento real")
    cadencia = df.cadence.where(df.v > 0.5).mean() * 2
    rejilla([
        ("Distancia", f"{km:.2f} km", None),
        ("Duración", mmss(minutos), f"Transcurrido: {mmss((extra.get('total_elapsed_time') or minutos * 60) / 60)}"),
        ("Ritmo medio", ritmo(minutos / km if km else np.nan) + " /km", None),
        ("FC media", num(df.fc.mean()) + " ppm", f"Máx: {num(df.fc.max())} ppm"),
        ("Cadencia", num(cadencia) + " spm", None),
        ("Desnivel", num(extra.get("total_ascent") if extra.get("total_ascent") is not None else np.nan, "+{:.0f} m"), None),
        ("TRIMP", num(t["trimp"], "{:.1f}"), None),
        ("Calorías", num(extra.get("total_calories") or np.nan) + " kcal", None)])

    por_km, por_vuelta = st.tabs(["Parciales por km", "Vueltas del reloj"])
    with por_km:
        filas, acumulado = [], 0.0
        for r, fc, dur in parciales_km(df):
            acumulado += dur / r
            filas.append({"KM": f"{acumulado:.0f}" if abs(acumulado - round(acumulado)) < 0.05 else f"{acumulado:.2f}",
                          "Ritmo": ritmo(r) + " /km", "FC": num(fc), "Tiempo": mmss(dur)})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
    trabajo = s["trabajo_ids"]
    estructura_real = []
    for k, v in enumerate(s["vueltas"]):
        fase = ("Entrenamiento" if k in trabajo else "Calentamiento" if trabajo and k < min(trabajo)
                else "Vuelta a la calma" if trabajo and k > max(trabajo) else "Recuperación")
        x = tramo(df, v)
        estructura_real.append((fase, v, x.fc.mean(), v["dur"] / 60 / v["km"] if v["km"] >= 0.05 else np.nan))
    with por_vuelta:
        st.dataframe(pd.DataFrame([{"Vuelta": k + 1, "Fase": f, "km": round(v["km"], 2), "Ritmo": ritmo(r),
                                    "FC": num(fc), "Tiempo": mmss(v["dur"] / 60)}
                                   for k, (f, v, fc, r) in enumerate(estructura_real)]),
                     hide_index=True, width="stretch")

    st.subheader("Eficiencia en los tramos de trabajo")
    st.caption("Ritmo frente a FC, cada kilómetro de las fases de entrenamiento. Abajo a la derecha = más eficiente. "
               "De azul (principio) a rojo (final).")
    puntos = [p for k in trabajo if k < len(s["vueltas"]) for p in parciales_km(tramo(df, s["vueltas"][k]))]
    puntos = [p for p in puntos if pd.notna(p[1]) and np.isfinite(p[0])]
    if puntos:
        x, y = [p[0] for p in puntos], [p[1] for p in puntos]
        fig = px.scatter(x=x, y=y, color=list(range(len(puntos))), color_continuous_scale="Turbo",
                         labels={"x": "Ritmo (más rápido →)", "y": "FC (ppm)"})
        fig.update_traces(marker_size=14, customdata=[ritmo(v) for v in x],
                          hovertemplate="%{customdata} /km · %{y:.0f} ppm<extra></extra>")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(autorange="reversed")
        eje_ritmo(fig, min(x), max(x))
        grafica(fig)
    else:
        st.info("No hay tramos de trabajo con FC.")

    st.subheader("Estructura realizada")
    for fase, v, fc, r in estructura_real:
        with st.container(border=True):
            st.markdown(f":orange[**{fase}**] &nbsp; {v['km']:.2f} km · {mmss(v['dur'] / 60)}")
            st.caption(f"Zona: {zona_fc(fc)[1]} · Ritmo: {ritmo(r)} /km · FC: {num(fc)} ppm")

def tabla(filas):
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")

def medidas(x):
    """(ritmo min/km, FC media, EF en m/min por pulsación) de un tramo."""
    x = x[x.v > 0.5].dropna(subset=["fc"])
    if x.empty: return np.nan, np.nan, np.nan
    return 1000 / x.v.mean() / 60, x.fc.mean(), ef(x)

def curva_pulso(x):
    st.subheader("La forma de la curva de pulso")
    fc = x.fc.rolling(30, min_periods=10).mean().to_numpy()
    if len(x) < 480 or not np.isfinite(fc).any():
        st.caption("Hace falta un bloque de al menos 8 minutos.")
        return
    meseta = int(np.argmax(fc >= np.nanmedian(fc) - 3))
    entrada, salida = float(fc[meseta]), float(x.fc.iloc[-120:].mean())
    # Codo: punto a partir del cual la pendiente se dispara y el ritmo cae
    y = x.iloc[meseta:].dropna(subset=["fc", "v"])
    codo, mejor = None, np.inf
    t = y.t.to_numpy() / 60
    for c in range(180, len(y) - 180, 30):
        a, b = np.polyfit(t[:c], y.fc.iloc[:c], 1), np.polyfit(t[c:], y.fc.iloc[c:], 1)
        error = (((np.polyval(a, t[:c]) - y.fc.iloc[:c]) ** 2).sum()
                 + ((np.polyval(b, t[c:]) - y.fc.iloc[c:]) ** 2).sum())
        if (b[0] > 1 and b[0] - a[0] > 0.8 and y.v.iloc[c:].mean() < y.v.iloc[:c].mean() * 0.99
                and error < mejor):
            codo, mejor = (y.t.iloc[c] - x.t.iloc[0]) / 60, error
    tabla([
        {"Indicador": "FC de entrada al bloque", "Valor": f"{entrada:.0f} ppm", "Lectura": f"Meseta en ~{meseta / 60:.0f} min"},
        {"Indicador": "FC de salida del bloque", "Valor": f"{salida:.0f} ppm", "Lectura": "–"},
        {"Indicador": "Deriva total", "Valor": f"{salida - entrada:+.0f} ppm en {mmss((len(x) - meseta) / 60)}",
         "Lectura": "Progresión suave" if codo is None else "Se dispara al final"},
        {"Indicador": "Codo detectado", "Valor": "Ninguno" if codo is None else f"Minuto {codo:.0f}",
         "Lectura": "Esfuerzo bajo control" if codo is None else "Ahí está hoy tu límite a ese ritmo"}])

def desacople(x):
    st.subheader("Cardiac drift: la métrica central")
    m = len(x) // 2
    mitades = [medidas(x.iloc[:m]), medidas(x.iloc[m:])]
    tabla([{"Mitad": n, "Ritmo": ritmo(r) + " /km", "m/min": num(1000 / r, "{:.1f}"), "FC": num(fc, "{:.1f}"),
            "EF": num(e, "{:.3f}")} for n, (r, fc, e) in zip(["1ª", "2ª"], mitades)])
    d = (mitades[0][2] - mitades[1][2]) / mitades[0][2] * 100
    if pd.notna(d):
        lectura = ("Sostienes el esfuerzo: ritmo asimilable." if d < 5 else
                   "Zona límite: en el techo de lo sostenible hoy." if d <= 8 else
                   "Ritmo excesivo para tu estado actual.")
        st.info(f"Desacople: **{d:.1f} %**. {lectura}")
    st.caption("Referencia: menos de 5 % bien; 5-8 % límite; más de 8 % excesivo. Usa el bloque completo, "
               "así que puede diferir de la deriva de Análisis, que ignora el inicio.")

def eficiencia_km(x, antes, despues):
    st.subheader("Eficiencia aeróbica")
    st.markdown("**Kilómetro a kilómetro dentro del bloque**")
    kms = [(r, fc, 1000 / r / fc) for r, fc, dur in parciales_km(x) if dur / r >= 0.5]
    ref = kms[1][2] if len(kms) > 1 else None
    tabla([{"Km": n, "Ritmo": ritmo(r), "FC": num(fc), "EF": num(e, "{:.3f}"),
            "Var. vs km 2": "FC aún subiendo" if n == 1 else "referencia" if n == 2 else
            f"{(e / ref - 1) * 100:+.1f} %"} for n, (r, fc, e) in enumerate(kms, 1)])
    st.markdown("**Calentamiento contra vuelta a la calma, a ritmo equivalente**")
    pares = [(a, b) for a in parciales_km(antes) for b in parciales_km(despues)
             if a[2] / a[0] >= 0.5 and b[2] / b[0] >= 0.5] if len(antes) and len(despues) else []
    if not pares:
        st.caption("No hay calentamiento y vuelta a la calma de al menos medio kilómetro para comparar.")
        return
    a, b = min(pares, key=lambda q: abs(q[0][0] - q[1][0]))
    tabla([{"Tramo": n, "Ritmo": ritmo(q[0]), "FC": num(q[1]), "EF": num(1000 / q[0] / q[1], "{:.3f}")}
           for n, q in (("Calentamiento", a), ("Vuelta a la calma", b))])
    if abs(a[0] - b[0]) > 0.5:
        st.caption("Los ritmos difieren más de 30 s/km: la comparación es poco fiable.")
    else:
        st.info(f"Diferencia de EF: {(a[0] * a[1] / (b[0] * b[1]) - 1) * 100:+.1f} %")

def mapa_eficiencia(s, bloques):
    st.subheader("Lap Efficiency: el mapa de la sesión")
    puntos = [p for x in bloques for p in parciales_km(x) if p[2] / p[0] >= 0.5 and pd.notna(p[1])]
    if len(puntos) < 3:
        st.caption("Hacen falta al menos 3 kilómetros de trabajo.")
        return
    r, fc = np.array([p[0] for p in puntos]), np.array([p[1] for p in puntos])
    fig = px.scatter(x=r, y=fc, color=list(range(len(r))), color_continuous_scale="Turbo",
                     labels={"x": "Ritmo (más rápido →)", "y": "FC (ppm)"})
    fig.update_traces(marker_size=14, customdata=[ritmo(v) for v in r],
                      hovertemplate="%{customdata} /km · %{y:.0f} ppm<extra></extra>")
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(autorange="reversed")
    eje_ritmo(fig, r.min(), r.max())
    grafica(fig, key=f"mapa{s['id']}")
    forma = ("Estirada en horizontal: ritmo irregular, bloque poco analizable." if r.std() * 60 >= 10 else
             "Estirada en vertical: el pulso sube sin ganar velocidad." if fc.std() >= 4 else
             "Racimo compacto: control de ritmo y de esfuerzo.")
    tercio = max(len(r) // 3, 1)
    eficiencia = 1000 / r / fc
    if eficiencia[-tercio:].mean() > eficiencia[:tercio].mean() * 1.01:
        forma += " Terminaste más eficiente de lo que empezaste."
    st.info(forma)
    tabla([{"Tramo": n, "Ritmo": ritmo(m[0]), "FC": num(m[1]), "EF": num(m[2], "{:.3f}")}
           for n, m in enumerate((medidas(x) for x in bloques), 1)])

def contraste(s, bloques, antes, despues):
    st.subheader("Contraste con tu perfil")
    umbral = s["tipo"] == "Umbral"
    z2 = (cfg["z2_min"], cfg["z2_max"])
    calidad = (cfg["fc_umbral"] - cfg["margen_umbral"], cfg["fc_umbral"] + 5) if umbral else z2
    objetivo = cfg["ritmo_umbral_seg" if umbral else "ritmo_z2_seg"] / 60
    st.markdown("**Objetivo contra ejecutado**")
    filas = []
    partes = [("Calentamiento", antes, z2, 0)] + [(f"Trabajo {n}", x, calidad, objetivo)
                                                  for n, x in enumerate(bloques, 1)] + [("Vuelta a la calma", despues, z2, 0)]
    for nombre, x, (lo, hi), obj in partes:
        r, fc, _ = medidas(x)
        if pd.notna(fc):
            filas.append({"Bloque": nombre, "Ritmo objetivo": ritmo(obj) if obj else "–", "Ritmo real": ritmo(r),
                          "FC objetivo": f"{lo}-{hi}", "FC real": f"{fc:.0f}",
                          "FC": "✅" if lo <= fc <= hi else "⬇️ baja" if fc < lo else "⬆️ alta"})
    tabla(filas)
    st.caption("Los objetivos salen de tus zonas y ritmos de Ajustes, no de un plan de cada día.")
    st.markdown("**Sesión contra referencias del perfil**")
    trabajo = pd.concat(bloques)
    r, fc, _ = medidas(trabajo)
    pico = s["df"].fc.max()
    bien = lambda ok: "Coherente" if ok else "Revisar"
    ref = [{"Referencia": "FC máxima", "Perfil": f"{cfg['fc_max']} ppm", "Sesión": f"{num(pico)} ppm",
            "Veredicto": bien(pico <= cfg["fc_max"])},
           {"Referencia": "FC umbral" if umbral else "Zona 2",
            "Perfil": f"{cfg['fc_umbral']} ppm" if umbral else f"{z2[0]}-{z2[1]} ppm",
            "Sesión": f"{num(fc)} ppm, {len(trabajo) / 60:.0f} min", "Veredicto": bien(calidad[0] <= fc <= calidad[1])}]
    if objetivo:
        ref.append({"Referencia": "Ritmo", "Perfil": ritmo(objetivo), "Sesión": ritmo(r),
                    "Veredicto": bien(abs(r - objetivo) * 60 <= 10)})
    lo, hi = {"Umbral": (7, 8), "Z2 corto": (2, 4), "Z2 tirada larga": (3, 5)}[s["tipo"]]
    rpe = s.get("rpe")
    ref.append({"Referencia": "RPE", "Perfil": f"{lo}-{hi} esperado", "Sesión": f"{rpe}/10" if rpe else "sin anotar",
                "Veredicto": bien(lo <= rpe <= hi) if rpe else "–"})
    tabla(ref)

def informe(s):
    df, v = s["df"], s["vueltas"]
    ids = [k for k in s["trabajo_ids"] if k < len(v)]
    bloques = [tramo(df, v[k]) for k in ids]
    if not bloques:
        st.info("Marca los bloques de trabajo en Análisis → Vueltas para generar el informe.")
        return
    antes = df[df.t < v[min(ids)]["ini"]]
    despues = df[df.t >= v[max(ids)]["ini"] + v[max(ids)]["dur"]]
    n = 0
    if len(bloques) > 1:
        n = st.selectbox("Bloque a analizar", range(len(bloques)), format_func=lambda k: f"Trabajo {k + 1}",
                         key=f"inf{s['id']}")
    curva_pulso(bloques[n])
    desacople(bloques[n])
    eficiencia_km(bloques[n], antes, despues)
    mapa_eficiencia(s, bloques)
    contraste(s, bloques, antes, despues)

def tarjeta_actividad(s):
    i, t = s["id"], s["total"]
    nombre = re.sub(r"[\s_-]*\d{8,}.*$", "", s["nombre"]) or f"Run {s['km']:.1f} km"
    fc = t["trab_fc"] or 0
    corte = max(cfg["z2_max"], cfg["fc_umbral"] - cfg["margen_umbral"] - 1)
    punto, zona = (("⚪", "Sin FC") if not fc else ("🔵", "Z1 Recuperación") if fc < cfg["z2_min"] else
                   ("🟢", "Z2 Suave") if fc <= cfg["z2_max"] else
                   ("🟠", "Z3 Moderado") if fc <= corte else ("🔴", "Umbral o más"))
    with st.container(border=True):
        st.markdown(f"{punto} **{nombre} · {s['tipo']}** &nbsp; {t['min']:.0f} min &nbsp; "
                    f":orange-badge[TRIMP {t['trimp']:.0f}]")
        st.caption(f"{s['dt']:%H:%M} · {s['estructura']} · {num(s['m']['temp'], '{:.0f} °C')}")
        st.markdown(f":green[**Real**] · {zona}")
        km = t["trab_km"]
        st.markdown(f"{t['trab_min']:.0f} min - {km:.1f} km · {ritmo(t['trab_min'] / km if km else np.nan)} min/km · "
                    f"{num(t['trab_w'] or np.nan)} W · {num(t['trab_fc'] or np.nan)} bpm · TRIMP {t['trimp']:.0f}")
        st.caption("Solo fases de entrenamiento (el TRIMP es de toda la salida)")
        if t["parciales"]:
            st.caption("laps min/km  " + " · ".join(ritmo(x) for x in t["parciales"]))
            st.caption("laps bpm  " + " · ".join(num(np.nan if x is None else x) for x in t["parciales_fc"]))
        if s.get("rpe") or s.get("sensacion"):
            st.markdown(f"**RPE {s.get('rpe') or '–'}/10** · {s.get('sensacion') or ''}")
        if s.get("notas"):
            st.caption(s["notas"])
        with st.expander("Editar", icon=":material/edit:"):
            nuevo = st.text_input("Nombre", s["nombre"], key=f"n{i}")
            tipo = st.selectbox("Tipo", TIPOS, TIPOS.index(s["tipo"]), key=f"e{i}")
            rpe = st.selectbox("Esfuerzo percibido (RPE 1-10)", [None] + list(range(1, 11)),
                               s.get("rpe") or 0, format_func=lambda x: str(x or "–"), key=f"r{i}")
            sen = st.selectbox("Sensaciones", SENSACIONES,
                               SENSACIONES.index(s.get("sensacion") or "–"), key=f"q{i}")
            notas = st.text_area("Comentarios", s.get("notas", ""), key=f"o{i}")
            if st.button("Guardar cambios", key=f"s{i}", type="primary"):
                indice[i].update(nombre=nuevo, tipo=tipo, rpe=rpe, notas=notas,
                                 sensacion=None if sen == "–" else sen)
                guardar_json("index.json", indice)
                renombrar(s)
                st.rerun()
            if st.toggle("Preparar descarga", key=f"p{i}"):
                data = store.bajar(ruta(i))
                if data:
                    st.download_button("Descargar .FIT", data,
                                       nombre_fichero(i, s["dt"], s["tipo"], s["km"]), key=f"d{i}")
            seguro = st.checkbox("Confirmo que quiero borrarlo", key=f"c{i}")
            if st.button("Borrar", key=f"b{i}", disabled=not seguro, icon=":material/delete:"):
                fichero = ruta(i)
                del indice[i]
                guardar_json("index.json", indice)
                store.borrar(fichero)
                st.rerun()

def tarjeta_fuerza(s):
    i, t = s["id"], s["total"]
    nombre = re.sub(r"[\s_-]*\d{8,}.*$", "", s["nombre"]) or "Fuerza"
    series = sum(len(v) for v in t["ejercicios"].values())
    kilos = sum((r or 0) * (w or 0) for v in t["ejercicios"].values() for r, w, _ in v)
    with st.container(border=True):
        st.markdown(f"🟣 **{nombre}** &nbsp; {t['min']:.0f} min &nbsp; :orange-badge[TRIMP {t['trimp']:.0f}]")
        st.caption(f"{s['dt']:%H:%M} · fuerza · {len(t['ejercicios'])} ejercicios · {series} series")
        st.markdown(f":green[**Real**] · {mmss(t['min'])} · {num(t['fc'] or np.nan)} ppm · "
                    f"{num(t['kcal'] or np.nan)} kcal · {kilos:.0f} kg movidos")
        propios = {**leer_json("ejercicios.json"), **s.get("nombres_ej", {})}
        for clave, v in t["ejercicios"].items():
            reps = "/".join(str(r or "–") for r, _, _ in v)
            pesos = sorted({w for _, w, _ in v if w})
            peso = f" · {'–'.join(f'{w:g}' for w in pesos)} kg" if pesos else ""
            tiempos = [d / 60 for _, _, d in v if d]
            tiempo = (f" · tiempo {mmss(sum(tiempos))} ({' / '.join(mmss(d) for d in tiempos)})"
                      if tiempos else "")
            st.caption(f"**{nombre_ejercicio(clave, propios)}**: {len(v)} series · {reps} reps{peso}{tiempo}")
        if s.get("rpe") or s.get("sensacion"):
            st.markdown(f"**RPE {s.get('rpe') or '–'}/10** · {s.get('sensacion') or ''}")
        if s.get("notas"):
            st.caption(s["notas"])
        with st.expander("Editar", icon=":material/edit:"):
            nuevo = st.text_input("Nombre", s["nombre"], key=f"n{i}")
            rpe = st.selectbox("Esfuerzo percibido (RPE 1-10)", [None] + list(range(1, 11)),
                               s.get("rpe") or 0, format_func=lambda x: str(x or "–"), key=f"r{i}")
            sen = st.selectbox("Sensaciones", SENSACIONES,
                               SENSACIONES.index(s.get("sensacion") or "–"), key=f"q{i}")
            notas = st.text_area("Comentarios", s.get("notas", ""), key=f"o{i}")
            st.markdown("**Nombres de los ejercicios**")
            nombres = {clave: st.text_input(nombre_ejercicio(clave, {}), nombre_ejercicio(clave, propios),
                                            key=f"ej{i}{clave}") for clave in t["ejercicios"]}
            if st.button("Guardar cambios", key=f"s{i}", type="primary"):
                indice[i].update(nombre=nuevo, rpe=rpe, notas=notas, sensacion=None if sen == "–" else sen)
                cambiados = {k: v.strip() for k, v in nombres.items() if v.strip() != nombre_ejercicio(k, propios)}
                indice[i]["nombres_ej"] = {**s.get("nombres_ej", {}), **cambiados}
                # con variante identificada, el nombre vale también para otras sesiones
                generales = {k: v for k, v in cambiados.items() if not k.endswith(":")}
                if generales:
                    guardar_json("ejercicios.json", {**leer_json("ejercicios.json"), **generales})
                guardar_json("index.json", indice)
                st.rerun()
            seguro = st.checkbox("Confirmo que quiero borrarlo", key=f"c{i}")
            if st.button("Borrar", key=f"b{i}", disabled=not seguro, icon=":material/delete:"):
                fichero = ruta(i)
                del indice[i]
                guardar_json("index.json", indice)
                store.borrar(fichero)
                st.rerun()

def tarjetas(s):
    m = s["m"]
    c = st.columns(4)
    c[0].metric("Ritmo del bloque", ritmo(m["ritmo"]) + " /km")
    c[1].metric("FC media", num(m["fc"]))
    c[2].metric("Potencia", num(m["potencia"]) + " W")
    c[3].metric("Tiempo en bloque", num(m["min"]) + " min")
    c = st.columns(4)
    c[0].metric("Eficiencia (EF)", num(m["ef"], "{:.3f}"))
    c[1].metric("Deriva", num(m["deriva"], "{:.1f} %"))
    c[2].metric("Tiempo en Z2", num(m["en_z2"], "{:.0f} %"))
    c[3].metric("Cadencia", num(m["cadencia"]))
    c = st.columns(4)
    c[0].metric("Temperatura", num(m["temp"], "{:.1f} °C"))
    c[1].metric("Ajuste por temperatura", num(m["ajuste"], "{:.1f} %"))
    c[2].metric("Ritmo corregido", ritmo(m["ritmo_corr"]) + " /km")
    c[3].metric("EF corregido", num(m["ef_corr"], "{:.3f}"))
    if pd.notna(m["deriva"]) and m["deriva"] > cfg["limite_deriva"]:
        st.warning("La deriva supera tu límite. Revisa calor, hidratación y ritmo de salida.")

def resumen_sesion(s, anteriores):
    """Frases sobre una sesión completa (con df), comparada con la anterior igual."""
    m, frases = s["m"], []
    if s["tipo"] == "Umbral":
        if pd.notna(m["fc"]):
            dif = m["fc"] - cfg["fc_umbral"]
            zona = ("por encima de" if dif > 3 else
                    "por debajo de" if dif < -cfg["margen_umbral"] else "en torno a")
            frases.append(f"Las series fueron a {m['fc']:.0f} ppm de media, {zona} tu FC umbral ({cfg['fc_umbral']}).")
        series = analisis_series(s["df"], s["vueltas"], s["trabajo_ids"])
        if len(series) >= 2:
            caida = (series.ritmo.iloc[-1] - series.ritmo.iloc[0]) * 60
            if caida > 5:
                frases.append(f"La última serie fue {caida:.0f} s/km más lenta que la primera: prueba a salir algo más suave.")
            elif caida < -5:
                frases.append(f"Fuiste de menos a más: la última serie fue {-caida:.0f} s/km más rápida que la primera.")
            elif pd.notna(caida):
                frases.append("Ritmo regular entre la primera y la última serie.")
    else:
        total = sum(s["zonas"])
        if total:
            fuera = (s["zonas"][1] + s["zonas"][2]) / total * 100
            if fuera > 20:
                frases.append(f"Te pasaste del máximo de Z2 ({cfg['z2_max']} ppm) el {fuera:.0f} % del tiempo: baja el ritmo.")
            else:
                frases.append(f"Buen control: solo el {fuera:.0f} % del tiempo por encima de Z2.")
    if pd.notna(m["deriva"]):
        if m["deriva"] > cfg["limite_deriva"]:
            frases.append(f"Deriva alta ({m['deriva']:.1f} %): revisa calor, hidratación y ritmo de salida.")
        else:
            frases.append(f"Deriva controlada ({m['deriva']:.1f} %).")
    previa = next((x for x in anteriores if x["dt"] < s["dt"] and x["tipo"] == s["tipo"]
                   and x["estructura"] == s["estructura"]), None)
    if previa:
        ritmo_dif = (m["ritmo_corr"] - previa["m"]["ritmo_corr"]) * 60
        fc_dif = m["fc"] - previa["m"]["fc"]
        ef_dif = (m["ef_corr"] / previa["m"]["ef_corr"] - 1) * 100
        if pd.notna(ritmo_dif) and pd.notna(fc_dif) and pd.notna(ef_dif):
            ritmo_txt = ("al mismo ritmo" if abs(ritmo_dif) < 2 else
                         f"{abs(ritmo_dif):.0f} s/km más {'lento' if ritmo_dif > 0 else 'rápido'}")
            fc_txt = ("con la misma FC" if abs(fc_dif) < 2 else
                      f"con {abs(fc_dif):.0f} ppm {'más' if fc_dif > 0 else 'menos'}")
            frases.append(f"Frente al {previa['dt']:%d/%m} (mismo entrenamiento): {ritmo_txt} y {fc_txt} "
                          f"(EF {ef_dif:+.1f} %, datos corregidos por temperatura).")
    return frases

def mostrar_resumen(s, anteriores):
    frases = resumen_sesion(s, anteriores)
    if frases:
        st.info("\n".join(f"- {f}" for f in frases))

def grafica(fig, key=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, width="stretch", key=key)

# ---------- Pantallas ----------
MENU = {"Inicio": "home", "Actividades": "folder", "Sesión": "directions_run",
        "Comparar": "compare_arrows", "Semanas": "calendar_month", "Evolución": "trending_up", "Ajustes": "settings"}

def ir(destino):
    st.session_state.pagina = destino

pagina = st.session_state.setdefault("pagina", "Inicio")
for nombre_menu, icono in MENU.items():
    st.sidebar.button(nombre_menu, icon=f":material/{icono}:", on_click=ir, args=(nombre_menu,),
                      type="primary" if nombre_menu == pagina else "tertiary", width="stretch")
st.sidebar.caption(f"Versión {VERSION_APP}")
st.sidebar.caption(f"Supabase: {BUCKET}" if URL else "Sin Supabase: carpeta local «datos».")

if pagina == "Ajustes":
    st.title("Ajustes")
    with st.form("ajustes"):
        nuevo = {k: st.number_input(ETIQUETAS[k], value=type(DEFECTO[k])(cfg[k]), min_value=type(DEFECTO[k])(0))
                 for k in DEFECTO}
        if st.form_submit_button("Guardar ajustes"):
            if nuevo["z2_min"] >= nuevo["z2_max"]:
                st.error("El mínimo de Z2 debe ser menor que el máximo.")
            else:
                guardar_json("settings.json", nuevo)
                st.success("Ajustes guardados")

elif pagina == "Actividades":
    st.title("Actividades")

    # Entradas del índice cuyo .FIT se ha borrado a mano en Supabase
    en_bucket = set(store.listar("fit"))
    huerfanos = [i for i in indice if ruta(i)[4:] not in en_bucket]
    if huerfanos:
        st.warning(f"{len(huerfanos)} actividades ya no tienen su fichero en el bucket.")
        if st.button("Quitarlas de la app", type="primary"):
            for i in huerfanos:
                del indice[i]
            guardar_json("index.json", indice)
            resumen = leer_json("resumen.json")
            guardar_json("resumen.json", {k: v for k, v in resumen.items() if k in indice})
            detalle.clear()
            st.rerun()

    aviso = st.session_state.pop("aviso_subida", None)
    if aviso:
        st.success(aviso)
    vuelta = st.session_state.setdefault("vuelta_subida", 0)
    subidos = st.file_uploader("Subir ficheros .FIT", type=["fit"],
                               accept_multiple_files=True, key=f"subida_{vuelta}")

    pendientes, repetidos, ignorados = {}, [], []
    for f in subidos or []:
        data = f.getvalue()
        i = hashlib.sha1(data).hexdigest()[:16]
        if i in indice or i in pendientes:  # ya guardado o repetido en esta tanda
            repetidos.append(f.name)
            continue
        try:
            df, vueltas, fecha = leer_fit(data)
            tipo = bloques_auto(limpiar(df), vueltas)[1]
        except NoEsRunning:
            fuerza = leer_fuerza(data)
            if fuerza:
                pendientes[i] = {"data": data, "dt": pd.Timestamp(fuerza["fecha"]), "Archivo": f.name,
                                 "Fecha": f"{pd.Timestamp(fuerza['fecha']):%d/%m/%Y %H:%M}", "km": 0.0, "Tipo": "Fuerza"}
            else:
                ignorados.append(f.name)
            continue
        except Exception as e:
            st.error(f"{f.name}: {e}")
            continue
        pendientes[i] = {"data": data, "dt": fecha, "Archivo": f.name, "Fecha": f"{fecha:%d/%m/%Y %H:%M}",
                         "km": round(df.distance.max() / 1000, 2), "Tipo": tipo}

    if ignorados:
        st.info(f"{len(ignorados)} ficheros ignorados por ser de otro deporte.")
    if repetidos:
        with st.expander(f"{len(repetidos)} ficheros ya guardados o duplicados (se omiten)"):
            st.markdown("\n".join(f"- {n}" for n in repetidos))

    if pendientes:
        tabla = pd.DataFrame.from_dict(pendientes, orient="index")[["Archivo", "Fecha", "km", "Tipo"]]
        clave_lote = hashlib.sha1("".join(pendientes).encode()).hexdigest()[:8]
        editada = st.data_editor(
            tabla, hide_index=True, key=f"lote_{clave_lote}", disabled=["Archivo", "Fecha", "km"],
            column_config={"Tipo": st.column_config.SelectboxColumn(options=TIPOS + ["Fuerza"], required=True)})

        if st.button(f"Guardar todos ({len(pendientes)})", type="primary"):
            barra = st.progress(0.0)
            for n, (i, p) in enumerate(pendientes.items(), 1):
                tipo_i = "Fuerza" if p["Tipo"] == "Fuerza" else editada.loc[i, "Tipo"]
                if tipo_i == "Fuerza":
                    tipo_i = p["Tipo"]
                fichero = nombre_fichero(i, p["dt"], tipo_i, p["km"])
                store.guardar(f"fit/{fichero}", p["data"])
                indice[i] = {"nombre": Path(p["Archivo"]).stem, "tipo": tipo_i,
                             "trabajo": None, "fichero": fichero}
                guardar_json("index.json", indice)  # si falla a medias, lo anterior queda guardado
                barra.progress(n / len(pendientes), text=f"{n} de {len(pendientes)}")
            st.session_state.aviso_subida = f"{len(pendientes)} entrenamientos guardados."
            st.session_state.vuelta_subida += 1  # vacía el selector de ficheros
            st.rerun()
    elif subidos:
        st.info("No hay ficheros nuevos que guardar.")

    if st.button("Importar .FIT subidos directamente al bucket"):
        nuevos = 0
        for carpeta in ["", "fit"]:
            for n in store.listar(carpeta):
                if not n.lower().endswith(".fit") or (carpeta == "fit" and f"fit/{n}" in {ruta(k) for k in indice}):
                    continue
                data = store.leer(f"{carpeta}/{n}" if carpeta else n)
                i = hashlib.sha1(data).hexdigest()[:16]
                if i in indice: continue
                try:
                    df, vueltas, fecha = leer_fit(data)
                except NoEsRunning:
                    fuerza = leer_fuerza(data)
                    if fuerza:
                        fichero = nombre_fichero(i, pd.Timestamp(fuerza["fecha"]), "Fuerza", 0)
                        store.guardar(f"fit/{fichero}", data)
                        indice[i] = {"nombre": n[:-4], "tipo": "Fuerza", "trabajo": None, "fichero": fichero}
                        nuevos += 1
                    continue
                except Exception as e:
                    st.error(f"{n}: {e}")
                    continue
                tipo_i = bloques_auto(limpiar(df), vueltas)[1]
                fichero = nombre_fichero(i, fecha, tipo_i, df.distance.max() / 1000)
                store.guardar(f"fit/{fichero}", data)
                indice[i] = {"nombre": n[:-4], "tipo": tipo_i, "trabajo": None, "fichero": fichero}
                nuevos += 1
        guardar_json("index.json", indice)
        st.success(f"{nuevos} ficheros importados. Revisa su tipo.")

    filtro = st.multiselect("Filtrar por tipo", TIPOS + ["Fuerza"], TIPOS + ["Fuerza"])
    actividades = todas()
    viejos = [s for s in actividades if pendiente_de_renombrar(s)]
    if viejos and st.button(f"Renombrar {len(viejos)} ficheros del bucket (fecha, tipo y km)"):
        barra = st.progress(0.0)
        for n, s in enumerate(viejos, 1):
            renombrar(s)
            barra.progress(n / len(viejos), text=f"{n} de {len(viejos)}")
        st.rerun()
    lista = [s for s in actividades + gym if s["tipo"] in filtro]
    if lista:
        semanas = sorted({lunes(s) for s in lista}, reverse=True)
        def nombre_semana(d):
            g = [s for s in lista if lunes(s) == d]
            return (f"{d:%d/%m} – {d + timedelta(days=6):%d/%m/%Y} · {len(g)} ses. · "
                    f"{sum(s['km'] for s in g):.1f} km · TRIMP {sum(s['total']['trimp'] for s in g):.0f}")
        semana = st.selectbox("Semana", semanas, format_func=nombre_semana)
        dia = None
        for s in sorted((s for s in lista if lunes(s) == semana), key=lambda x: x["dt"]):
            if s["dt"].date() != dia:
                dia = s["dt"].date()
                st.markdown(f"#### {DIAS[dia.weekday()]} {dia:%d/%m}")
            (tarjeta_fuerza if s["tipo"] == "Fuerza" else tarjeta_actividad)(s)

    if no_running:
        st.warning(f"Hay {len(no_running)} ficheros guardados de otros deportes.")
        seguro = st.checkbox("Confirmo que quiero borrarlos")
        if st.button("Borrarlos de Supabase", disabled=not seguro):
            ficheros = [ruta(i) for i in no_running]
            for i in no_running:
                del indice[i]
            guardar_json("index.json", indice)
            for fichero in ficheros:
                store.borrar(fichero)
            st.rerun()

    st.divider()
    aviso_borrado = st.session_state.pop("aviso_borrado", None)
    if aviso_borrado:
        st.success(aviso_borrado)
    if st.button("Borrar todos los ficheros", icon=":material/delete_forever:"):
        st.session_state.borrar_todo = True
    if st.session_state.get("borrar_todo"):
        rutas = [f"{c}/{n}" if c else n for c in ["", "fit"]
                 for n in store.listar(c) if n.lower().endswith(".fit")]
        st.warning(f"Se van a borrar **{len(rutas)} ficheros .FIT** de «{BUCKET if URL else 'datos'}» "
                   "y todas las actividades de la app (nombres, tipos, bloques y temperaturas). "
                   "No se puede deshacer. Los ajustes se conservan.")
        a, b = st.columns(2)
        if a.button("Sí, borrar todo", type="primary"):
            for n in range(0, len(rutas), 100):
                store.borrar_varios(rutas[n:n + 100])
            quedan = set(store.listar("fit")) | set(store.listar(""))
            if any(r.rsplit("/", 1)[-1] in quedan for r in rutas):
                st.error("No se han podido borrar todos los ficheros. Revisa los permisos de borrado en Supabase.")
                st.stop()
            guardar_json("index.json", {})
            guardar_json("resumen.json", {})
            detalle.clear()
            st.session_state.borrar_todo = False
            st.session_state.vuelta_subida += 1
            st.session_state.aviso_borrado = f"{len(rutas)} ficheros borrados."
            st.rerun()
        if b.button("Cancelar"):
            st.session_state.borrar_todo = False
            st.rerun()

else:
    ses = todas()
    if not ses:
        st.title(pagina)
        st.info("Todavía no hay entrenamientos guardados.")
        st.button("Subir entrenamientos", on_click=ir, args=("Actividades",), type="primary")
        st.stop()

    if pagina == "Inicio":
        ult = ses[0]
        semana = [s for s in ses if s["dt"].date() >= ult["dt"].date() - timedelta(days=6)]
        st.title("Hola de nuevo")
        st.markdown(f"En los 7 días hasta el **{ult['dt']:%d/%m}** hiciste "
                    f"**{sum(s['km'] for s in semana):.1f} km** en **{len(semana)}** sesiones.")
        for col, t in zip(st.columns(3), TIPOS):
            g = [s for s in ses if s["tipo"] == t]
            if not g: col.metric(t, "–"); continue
            delta = f"{g[0]['m']['ef_corr'] - g[1]['m']['ef_corr']:+.3f} EF corregido" if len(g) > 1 else None
            col.metric(f"{t} · {g[0]['dt']:%d/%m}", ritmo(g[0]["m"]["ritmo"]) + " /km", delta)
        st.subheader("Última sesión")
        st.caption(etiqueta(ult))
        mostrar_resumen(completa(ult), ses)
        tarjetas(ult)

    elif pagina == "Sesión":
        s = ses[st.selectbox("Sesión", range(len(ses)), format_func=lambda k: etiqueta(ses[k]))]
        s = completa(s)
        st.header(f":orange[{re.sub(r'[\s_-]*\d{8,}.*$', '', s['nombre']) or s['tipo']}]")
        st.caption(f"{DIAS[s['dt'].weekday()]} {s['dt']:%d/%m/%Y %H:%M} · {s['total']['min']:.0f} min · "
                   f"TRIMP {s['total']['trimp']:.1f} · {s['tipo']}")
        t_sesion, t_analisis, t_informe = st.tabs(["Sesión", "Análisis", "Informe"])
        with t_sesion:
            pestana_sesion(s)
        with t_informe:
            mostrar_resumen(s, ses)
            if s.get("rpe") or s.get("sensacion"):
                st.markdown(f"**RPE {s.get('rpe') or '–'}/10** · {s.get('sensacion') or ''}")
            st.write(s.get("notas") or "Sin comentarios. Puedes añadirlos en Actividades → Editar.")
            informe(s)
        with t_analisis:
            tarjetas(s)
            with st.expander("Temperatura real (si el reloj marcó de más)"):
                real = st.number_input("°C (vacío = la del reloj)", -20.0, 50.0, s.get("temp"), 0.5, key=f"tmp{s['id']}")
                if st.button("Guardar temperatura"):
                    indice[s["id"]]["temp"] = real
                    guardar_json("index.json", indice)
                    st.rerun()
            df = s["df"].assign(minuto=lambda d: d.t / 60)
            v = df.v.where(df.v > 0.5).rolling(15, min_periods=1).mean()
            df["ritmo"] = 1000 / v / 60
            for col, titulo in [("fc", "Frecuencia cardíaca"), ("ritmo", "Ritmo (min/km)"), ("power", "Potencia (W)"), ("temperature", "Temperatura del reloj (°C)")]:
                fig = px.line(df, x="minuto", y=col, title=titulo, render_mode="svg")
                if col == "ritmo":
                    valores, formato = [ritmo(y) for y in df[col]], "Ritmo %{customdata[1]} /km"
                else:
                    valores = [num(y) for y in df[col]]
                    formato = {"fc": "FC %{customdata[1]} ppm", "power": "Potencia %{customdata[1]} W",
                               "temperature": "%{customdata[1]} °C"}[col]
                fig.update_traces(customdata=list(zip([mmss(x) for x in df.minuto], valores)),
                                  hovertemplate="Tiempo %{customdata[0]}<br>" + formato + "<extra></extra>")
                for k in s["trabajo_ids"]:
                    l = s["vueltas"][k]
                    fig.add_vrect(x0=l["ini"] / 60, x1=(l["ini"] + l["dur"]) / 60, opacity=0.12, fillcolor="#3b82c4", line_width=0)
                if col == "fc":
                    fig.add_hrect(y0=cfg["z2_min"], y1=cfg["z2_max"], opacity=0.12, fillcolor="green", line_width=0)
                    es_umbral = s["tipo"] == "Umbral"
                    fig.add_hline(y=cfg["fc_umbral" if es_umbral else "z2_max"], line_dash="dash",
                                  annotation_text="FC umbral" if es_umbral else "Límite Z2")
                if col == "ritmo" and df.ritmo.notna().any():
                    rapido, lento = df.ritmo.quantile([0.01, 0.98])
                    fig.update_yaxes(range=[lento + 0.3, rapido - 0.3])  # invertido: rápido arriba
                    eje_ritmo(fig, rapido - 0.3, lento + 0.3)
                grafica(fig)

            series = analisis_series(s["df"], s["vueltas"], s["trabajo_ids"])
            if len(series) >= 2:
                st.subheader("Análisis de series")
                a, b = st.columns(2)
                caida = (series.ritmo.iloc[-1] - series.ritmo.iloc[0]) * 60
                a.metric("Última serie frente a la primera", num(caida, "{:+.0f} s/km"),
                         help="Positivo: la última fue más lenta")
                b.metric("Cambio de FC media", num(series.fc.iloc[-1] - series.fc.iloc[0], "{:+.0f} ppm"))
                st.dataframe(pd.DataFrame({
                    "Serie": range(1, len(series) + 1), "Ritmo": series.ritmo.map(ritmo),
                    "FC media": series.fc.map(num), "FC máx": series.fc_max.map(num),
                    "W": series.potencia.map(num), "EF": series.ef.map(lambda x: num(x, "{:.3f}")),
                    "Bajada FC en 1 min": series.baja.map(num)}), hide_index=True, width="stretch")

            st.subheader("Vueltas")
            filas = []
            for k, l in enumerate(s["vueltas"]):
                x = tramo(s["df"], l)
                filas.append({"Trabajo": k in s["trabajo_ids"], "Vuelta": k + 1, "Min": round(l["dur"] / 60, 2),
                              "km": round(l["km"], 2), "Ritmo": ritmo(l["dur"] / 60 / l["km"]) if l["km"] else "–",
                              "FC": num(x.fc.mean()), "W": num(x.power.mean())})
            if filas:
                t = st.data_editor(pd.DataFrame(filas), hide_index=True, key=f"v{s['id']}",
                                   disabled=["Vuelta", "Min", "km", "Ritmo", "FC", "W"])
                a, b = st.columns(2)
                if a.button("Guardar bloques de trabajo"):
                    indice[s["id"]]["trabajo"] = [int(k) for k in t.index[t.Trabajo]]
                    guardar_json("index.json", indice)
                    st.rerun()
                if b.button("Volver a detección automática"):
                    indice[s["id"]]["trabajo"] = None
                    guardar_json("index.json", indice)
                    st.rerun()
            gps = s["df"].dropna(subset=["position_lat", "position_long"])
            if len(gps) and st.toggle("Mostrar mapa"):
                st.map(pd.DataFrame({"lat": gps.position_lat * 180 / 2**31, "lon": gps.position_long * 180 / 2**31}), size=3)

    elif pagina == "Semanas":
        st.title("Carga semanal")
        filas = pd.DataFrame([{"Semana": s["dt"].date() - timedelta(days=s["dt"].weekday()), "km": s["km"],
                               "Sesiones": 1, "Suave": s["zonas"][0] / 3600, "Medio": s["zonas"][1] / 3600,
                               "Intenso": s["zonas"][2] / 3600} for s in ses])
        semanas = filas.groupby("Semana").sum()
        todas_semanas = [d.date() for d in pd.date_range(semanas.index.min(), semanas.index.max(), freq="7D")]
        semanas = semanas.reindex(todas_semanas, fill_value=0).tail(
            st.slider("Semanas a mostrar", 4, 52, 12))
        horas = semanas[["Suave", "Medio", "Intenso"]]
        total = horas.to_numpy().sum()
        a, b, c = st.columns(3)
        a.metric("km por semana (media)", num(semanas.km.mean(), "{:.1f}"))
        b.metric("Horas por semana (media)", num(total / len(semanas), "{:.1f}"))
        c.metric("Tiempo suave", num(horas.Suave.sum() / total * 100 if total else np.nan, "{:.0f} %"),
                 help="FC hasta el máximo de tu Z2. Referencia habitual: en torno al 80 %")
        eje_x = [f"{d:%d/%m/%y}" for d in semanas.index]
        grafica(px.bar(x=eje_x, y=semanas.km, title="Kilómetros", labels={"x": "Semana del", "y": "km"}))
        fig = px.bar(horas.set_axis(eje_x), title="Horas por zona de FC",
                     color_discrete_map={"Suave": "#2e9e6b", "Medio": "#e0a530", "Intenso": "#d9534f"},
                     labels={"index": "Semana del", "value": "Horas", "variable": "Zona"})
        fig.update_traces(hovertemplate="%{x}: %{y:.1f} h")
        grafica(fig)

    elif pagina == "Comparar":
        st.title("Comparar entrenamientos")
        filtro = st.radio("Tipo", ["Todos"] + TIPOS, horizontal=True)
        candidatas = [s for s in ses if filtro in ("Todos", s["tipo"])]
        grupos = {}
        for s in candidatas:
            grupos.setdefault(f"{s['tipo']} · {s['estructura']}", []).append(s)
        grupo = st.selectbox("Mismo entrenamiento", ["Cualquiera"] + sorted(grupos),
                             format_func=lambda g: g if g not in grupos else f"{g}  ({len(grupos[g])} sesiones)")
        por_id = {s["id"]: s for s in grupos.get(grupo, candidatas)}
        ids = st.multiselect("Elige 2 o más sesiones", list(por_id), list(por_id)[:2],
                             format_func=lambda k: etiqueta(por_id[k]), key=f"cmp_{filtro}_{grupo}")
        if len(ids) < 2:
            st.info("Elige al menos 2 sesiones.")
            st.stop()
        sel = [completa(por_id[k]) for k in ids]
        corto = {s["id"]: f"{s['dt']:%d/%m/%y} {s['estructura']} ({s['id'][:4]})" for s in sel}

        campos = [("Ritmo (/km)", "ritmo", None), ("FC media", "fc", "{:.0f}"), ("Potencia (W)", "potencia", "{:.0f}"),
                  ("Eficiencia (EF)", "ef", "{:.3f}"), ("Deriva (%)", "deriva", "{:.1f}"),
                  ("Tiempo en Z2 (%)", "en_z2", "{:.0f}"), ("Cadencia", "cadencia", "{:.0f}"),
                  ("Minutos en bloque", "min", "{:.0f}"),
                  ("Temperatura (°C)", "temp", "{:.1f}"), ("Ajuste temperatura (%)", "ajuste", "{:.1f}"),
                  ("Ritmo corregido (/km)", "ritmo_corr", None), ("EF corregido", "ef_corr", "{:.3f}")]
        tabla = {"Métrica": [c[0] for c in campos]}
        for s in sel:
            tabla[corto[s["id"]]] = [ritmo(s["m"][k]) if f is None else num(s["m"][k], f) for _, k, f in campos]
        st.dataframe(pd.DataFrame(tabla), hide_index=True, width="stretch")
        if len({s["tipo"] for s in sel}) > 1:
            st.caption("Estás mezclando tipos de entrenamiento: compara las cifras con cuidado.")

        metrica = st.selectbox("Gráfica", ["Frecuencia cardíaca", "Ritmo (min/km)", "Potencia (W)", "Cadencia"])
        eje = st.radio("Eje horizontal", ["Minutos", "Kilómetros"], horizontal=True)
        alinear = st.toggle("Alinear por el inicio del primer bloque de trabajo", value=True)
        curvas = []
        for s in sel:
            df = s["df"]
            x = df.t / 60 if eje == "Minutos" else df.distance / 1000
            if alinear and s["trabajo_ids"]:
                ini = s["vueltas"][s["trabajo_ids"][0]]["ini"]
                x = x - x[df.t >= ini].iloc[0]
            if metrica == "Frecuencia cardíaca":
                y = df.fc
            elif metrica == "Potencia (W)":
                y = df.power.rolling(15, min_periods=1).mean()
            elif metrica == "Cadencia":
                y = df.cadence.where(df.v > 0.5) * 2
            else:
                y = 1000 / df.v.where(df.v > 0.5).rolling(15, min_periods=1).mean() / 60
            desfase = st.slider(f"Desplazar {corto[s['id']]} ({eje.lower()})", -20.0, 20.0, 0.0, 0.25,
                                key=f"off_{s['id']}_{eje}")
            curvas.append(pd.DataFrame({eje: x + desfase, metrica: y, "Sesión": corto[s["id"]]}))
        todo = pd.concat(curvas)
        es_ritmo = metrica.startswith("Ritmo")
        todo["valor"] = [ritmo(y) + " /km" if es_ritmo else num(y) for y in todo[metrica]]
        todo["punto"] = [mmss(x) if eje == "Minutos" else f"km {num(x, '{:.2f}')}" for x in todo[eje]]
        fig = px.line(todo, x=eje, y=metrica, color="Sesión", render_mode="svg", custom_data=["punto", "valor"])
        fig.update_traces(hovertemplate="%{customdata[1]} · %{customdata[0]}")
        fig.update_xaxes(hoverformat=".0f" if eje == "Minutos" else ".1f")  # cabecera sin decimales largos
        fig.update_layout(legend=dict(orientation="h", y=-0.25), hovermode="x unified")
        if metrica.startswith("Ritmo"):
            fig.update_yaxes(autorange="reversed")
            eje_ritmo(fig, todo[metrica].quantile(0.01), todo[metrica].quantile(0.99))
        grafica(fig)

    else:
        st.title("Evolución")
        tipo = st.radio("Tipo", TIPOS, horizontal=True)
        del_tipo = [x for x in ses if x["tipo"] == tipo][::-1]
        if not del_tipo:
            st.info("No hay sesiones de este tipo.")
        else:
            nombres = [x["estructura"] for x in del_tipo]
            grupo = st.selectbox("Entrenamiento", sorted(set(nombres), key=nombres.count, reverse=True) + ["Todos"],
                                 format_func=lambda g: g if g == "Todos" else f"{g}  ({nombres.count(g)} sesiones)",
                                 key=f"evo_{tipo}")
            g = [x for x in del_tipo if grupo in ("Todos", x["estructura"])]
            corregir = st.toggle("Corregir por temperatura", value=True)
            suf = "_corr" if corregir else ""
            fechas = pd.to_datetime([x["dt"].date() for x in g])
            dias = np.array([(f - fechas[0]).days for f in fechas], dtype=float)
            if len(g) < 3:
                st.caption("Hacen falta al menos 3 sesiones para dibujar la tendencia.")
            for titulo, clave, formato in [("Ritmo (min/km)", "ritmo" + suf, ritmo), ("FC media", "fc", num),
                                           ("Eficiencia (EF)", "ef" + suf, lambda v: num(v, "{:.3f}")),
                                           ("Deriva (%)", "deriva", lambda v: num(v, "{:.1f}"))]:
                y = np.array([x["m"][clave] for x in g], dtype=float)
                fig = px.line(x=fechas, y=y, markers=True, title=titulo, labels={"x": "Fecha", "y": ""})
                fig.update_traces(customdata=[formato(v) for v in y],
                                  hovertemplate="%{x|%d/%m/%Y}: %{customdata}<extra></extra>")
                ok = np.isfinite(y)
                if ok.sum() >= 3 and len(set(dias[ok])) >= 2:
                    recta = np.polyval(np.polyfit(dias[ok], y[ok], 1), dias)
                    fig.add_scatter(x=fechas, y=recta, mode="lines", line=dict(dash="dash"),
                                    hoverinfo="skip", showlegend=False)
                if clave.startswith("ritmo") and ok.any():
                    fig.update_yaxes(autorange="reversed")
                    eje_ritmo(fig, y[ok].min(), y[ok].max())
                grafica(fig)
            st.dataframe(pd.DataFrame([{"Fecha": f"{x['dt']:%d/%m/%Y}", "Entrenamiento": x["estructura"],
                                        "Ritmo": ritmo(x["m"]["ritmo" + suf]), "FC": num(x["m"]["fc"]),
                                        "EF": num(x["m"]["ef" + suf], "{:.3f}"),
                                        "Deriva %": num(x["m"]["deriva"], "{:.1f}"),
                                        "Temp °C": num(x["m"]["temp"], "{:.1f}")} for x in g]),
                         hide_index=True)
