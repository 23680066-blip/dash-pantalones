# Dashboard de Ventas e Inventario - Proyecto Final INC-2505
# Ejecutar con: streamlit run app.py
# Archivos requeridos en la misma carpeta:
#   datos_limpios.csv
#   catalogo_recalculado.csv
#
# K-means se calcula dentro de esta aplicación; no se necesita productos_kmeans.csv.
# Las ventas y costos son simulados. El catálogo contiene referencias habituales del negocio.

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy import stats

# ---------------- Configuración visual ----------------
st.set_page_config(
    page_title="Dashboard | Ventas e inventario",
    layout="wide"
)

LAVANDA = "#A78BFA"
MORADO = "#6D28D9"
MORADO_OSCURO = "#4C1D95"
LILA_CLARO = "#F3EEFF"
LILA_MEDIO = "#DDD0FF"
MALVA = "#B794C7"
GRIS = "#6B6475"
BLANCO = "#FFFFFF"

plt.rcParams.update({
    "figure.dpi": 120,
    "figure.facecolor": BLANCO,
    "axes.facecolor": BLANCO,
    "axes.edgecolor": "#D8CDEA",
    "axes.labelcolor": MORADO_OSCURO,
    "text.color": MORADO_OSCURO,
    "xtick.color": GRIS,
    "ytick.color": GRIS,
    "axes.titleweight": "bold",
    "axes.titlecolor": MORADO_OSCURO,
    "font.size": 9,
})

FINANCIERAS = {
    "ing1", "ing2", "costo", "util1", "util2",
    "Costo_Compra_Simulado", "Precio_Habitual",
    "Precio_Escenario_Promocion"
}

# ---------------- Funciones ----------------
@st.cache_data
def cargar_datos():
    ventas = pd.read_csv("datos_limpios.csv", parse_dates=["Fecha"])
    catalogo = pd.read_csv("catalogo_recalculado.csv")

    requeridas_v = {
        "Fecha", "Cantidad", "ID_Venta", "Categoria", "Genero", "Corte",
        "Marca", "Dia_Semana", "Tipo_Dia", "ID_Vendedor_Seudonimo",
        "ID_Producto", "Nombre_Producto", "ing1", "ing2", "costo",
        "util1", "util2"
    }
    requeridas_c = {
        "ID_Producto", "Nombre_Producto", "Genero", "Corte",
        "Stock_Inicial", "vendidas_calc", "entradas_calc",
        "stock_final_calc", "Costo_Compra_Simulado"
    }
    faltan_v = requeridas_v - set(ventas.columns)
    faltan_c = requeridas_c - set(catalogo.columns)
    if faltan_v or faltan_c:
        raise ValueError(
            f"Columnas faltantes. Ventas: {sorted(faltan_v)}. "
            f"Catálogo: {sorted(faltan_c)}"
        )

    ventas["Corte"] = ventas["Corte"].fillna("N/A (no aplica)")
    catalogo["Corte"] = catalogo["Corte"].fillna("N/A (no aplica)")
    return ventas, catalogo


def moneda(valor):
    return f"${valor:,.2f} MXN"


def grafica_barras(datos, x, y, titulo, etiqueta_y, horizontal=False):
    fig, ax = plt.subplots(figsize=(8, 4))
    paleta = [LAVANDA, MORADO, MALVA, "#C4B5FD", "#8B5CF6", "#D8B4FE"]
    colores = [paleta[i % len(paleta)] for i in range(len(datos))]
    if horizontal:
        datos = datos.sort_values(y)
        ax.barh(datos[x].astype(str), datos[y], color=colores)
    else:
        ax.bar(datos[x].astype(str), datos[y], color=colores)
        ax.tick_params(axis="x", rotation=28)
    ax.set_title(titulo, pad=12)
    ax.set_ylabel(etiqueta_y)
    ax.grid(axis="y" if not horizontal else "x", alpha=.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def grafica_pastel(datos, etiqueta, valor, titulo):
    fig, ax = plt.subplots(figsize=(6, 4))
    paleta_base = [LAVANDA, MORADO, MALVA, "#C4B5FD", "#8B5CF6", "#D8B4FE", "#E9D5FF"]
    paleta = [paleta_base[i % len(paleta_base)] for i in range(len(datos))]
    ax.pie(
        datos[valor], labels=datos[etiqueta].astype(str), autopct="%1.1f%%",
        startangle=90, colors=paleta,
        wedgeprops={"edgecolor": BLANCO, "linewidth": 1.5},
        textprops={"color": MORADO_OSCURO}
    )
    ax.set_title(titulo, pad=12)
    fig.tight_layout()
    return fig


def filtro_multiselect(etiqueta, serie):
    opciones = sorted(serie.dropna().astype(str).unique().tolist())
    return st.sidebar.multiselect(etiqueta, opciones, default=opciones)


def calcular_kmeans(catalogo, ventas, k):
    resumen = ventas.groupby("ID_Producto").agg(
        unidades=("Cantidad", "sum"),
        ingresos=("ing1", "sum"),
        utilidad=("util1", "sum")
    ).reset_index()
    base = catalogo[["ID_Producto", "Nombre_Producto", "Categoria", "Genero", "Corte", "Marca"]].merge(
        resumen, on="ID_Producto", how="left"
    ).fillna({"unidades": 0, "ingresos": 0, "utilidad": 0})
    variables = ["unidades", "ingresos", "utilidad"]
    escalador = StandardScaler()
    X = escalador.fit_transform(base[variables])
    modelo = KMeans(n_clusters=k, random_state=42, n_init=20)
    base["cluster"] = modelo.fit_predict(X)
    silueta = silhouette_score(X, base["cluster"]) if len(base) > k else np.nan
    return base, silueta


# ---------------- Carga ----------------
st.markdown(
    f"""
    <style>
    .stApp {{ background: linear-gradient(180deg, #FBF9FF 0%, #FFFFFF 42%); }}
    h1, h2, h3 {{ color: {MORADO_OSCURO}; }}
    [data-testid="stSidebar"] {{ background: #F3EEFF; }}
    [data-testid="stMetric"] {{
        background: #FFFFFF; border: 1px solid #E5DDF3;
        padding: 13px 15px; border-radius: 13px;
    }}
    div[data-testid="stTabs"] button {{
        color: {MORADO_OSCURO}; font-weight: 600;
    }}
    /* Evita acentos rojos del tema predeterminado de Streamlit. */
    [data-testid="stAlert"] {{
        background: #F3EEFF !important;
        border: 1px solid #D8CDEA !important;
        color: #4C1D95 !important;
    }}
    [data-testid="stAlert"] svg {{
        color: #8B5CF6 !important;
        fill: #8B5CF6 !important;
    }}
    button[kind="primary"], button[kind="secondary"] {{
        border-color: #A78BFA !important;
    }}
    button[kind="primary"] {{
        background: #6D28D9 !important;
        color: white !important;
    }}
    input:focus, textarea:focus {{
        border-color: #8B5CF6 !important;
        box-shadow: 0 0 0 1px #8B5CF6 !important;
    }}
    .nota {{
        background: #F3EEFF; border-left: 4px solid {LAVANDA};
        padding: 12px 15px; border-radius: 8px; color: #403451;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🪻 Dashboard de ventas e inventario")
st.caption("Proyecto final · Análisis y Exploración de Datos (INC-2505) · Tecnológico de Cuautla")
st.markdown(
    '<div class="nota"><b>Alcance de los datos:</b> las ventas, costos, ingresos y utilidades '
    'son simulados con fines académicos. El catálogo de dama y sus referencias habituales '
    'de inventario proceden del negocio. Los resultados no deben interpretarse como ventas '
    'reales ni como evidencia de una respuesta real del mercado.</div>',
    unsafe_allow_html=True
)

try:
    ventas, catalogo = cargar_datos()
except Exception as error:
    st.error(f"No se pudieron cargar los archivos: {error}")
    st.info("Coloca datos_limpios.csv y catalogo_recalculado.csv junto a app.py.")
    st.stop()

# ---------------- Acceso financiero opcional ----------------
st.sidebar.header("Panel y filtros")
st.sidebar.caption("El acceso financiero se configura mediante st.secrets.")
es_admin = False
try:
    clave_configurada = st.secrets.get("admin_password", "")
except Exception:
    clave_configurada = ""

if clave_configurada:
    clave_ingresada = st.sidebar.text_input("Contraseña de administración", type="password")
    es_admin = bool(clave_ingresada) and clave_ingresada == clave_configurada
    if not es_admin:
        st.sidebar.caption("Vista de consulta. Los datos financieros permanecen ocultos.")
else:
    st.sidebar.info(
        "Vista de consulta activa. Para habilitar el área financiera, configura "
        "admin_password en .streamlit/secrets.toml."
    )

escenario = st.sidebar.radio(
    "Escenario para las métricas",
    ["Precio habitual ($400)", "Promoción entubado dama ($380)"]
)
col_ing = "ing1" if escenario.startswith("Precio habitual") else "ing2"
col_util = "util1" if escenario.startswith("Precio habitual") else "util2"

fmin = ventas["Fecha"].min().date()
fmax = ventas["Fecha"].max().date()
fechas = st.sidebar.date_input(
    "Periodo", value=(fmin, fmax), min_value=fmin, max_value=fmax
)
if isinstance(fechas, (tuple, list)) and len(fechas) == 2:
    inicio, fin = fechas
else:
    inicio = fin = fechas

categorias = filtro_multiselect("Categoría", ventas["Categoria"])
generos = filtro_multiselect("Género", ventas["Genero"])
cortes = filtro_multiselect("Corte", ventas["Corte"])
marcas = filtro_multiselect("Marca", ventas["Marca"])
vendedores = filtro_multiselect("Vendedor", ventas["ID_Vendedor_Seudonimo"])
tipos_dia = filtro_multiselect("Tipo de día", ventas["Tipo_Dia"])

df = ventas[
    ventas["Fecha"].dt.date.between(inicio, fin)
    & ventas["Categoria"].astype(str).isin(categorias)
    & ventas["Genero"].astype(str).isin(generos)
    & ventas["Corte"].astype(str).isin(cortes)
    & ventas["Marca"].astype(str).isin(marcas)
    & ventas["ID_Vendedor_Seudonimo"].astype(str).isin(vendedores)
    & ventas["Tipo_Dia"].astype(str).isin(tipos_dia)
].copy()

if df.empty:
    st.warning("No hay registros para los filtros seleccionados. Modifica algún filtro.")
    st.stop()

# ---------------- Indicadores generales ----------------
unidades = int(df["Cantidad"].sum())
tickets = int(df["ID_Venta"].nunique())
lineas = len(df)
promedio_ticket = unidades / tickets if tickets else 0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Unidades vendidas", f"{unidades:,}")
m2.metric("Tickets", f"{tickets:,}")
m3.metric("Unidades por ticket", f"{promedio_ticket:.2f}")
m4.metric("Registros de venta", f"{lineas:,}")

if es_admin:
    ingresos = float(df[col_ing].sum())
    costos = float(df["costo"].sum())
    utilidad = float(df[col_util].sum())
    margen = utilidad / ingresos * 100 if ingresos else 0
    a, b, c, d = st.columns(4)
    a.metric("Ingresos", moneda(ingresos))
    b.metric("Costos simulados", moneda(costos))
    c.metric("Utilidad bruta simulada", moneda(utilidad))
    d.metric("Margen bruto", f"{margen:.1f}%")

tab_res, tab_tiempo, tab_desc, tab_inf, tab_esc, tab_inv, tab_km, tab_datos = st.tabs([
    "Resumen", "Comportamiento temporal", "Descriptiva", "Inferencia",
    "Escenarios", "Inventario", "K-means", "Datos y metodología"
])

# ---------------- Resumen ----------------
with tab_res:
    st.subheader("¿Qué productos tienen mayor movimiento?")
    por_corte = df.groupby("Corte", as_index=False).agg(unidades=("Cantidad", "sum"))
    por_corte = por_corte.sort_values("unidades", ascending=False)
    por_marca = df.groupby("Marca", as_index=False).agg(unidades=("Cantidad", "sum"))
    por_marca = por_marca.sort_values("unidades", ascending=False)

    izq, der = st.columns(2)
    with izq:
        st.pyplot(grafica_barras(por_corte, "Corte", "unidades", "Unidades por corte", "Unidades"))
    with der:
        st.pyplot(grafica_barras(por_marca, "Marca", "unidades", "Unidades por marca", "Unidades"))

    st.subheader("Composición de las ventas")
    por_genero = df.groupby("Genero", as_index=False).agg(unidades=("Cantidad", "sum"))
    por_categoria = df.groupby("Categoria", as_index=False).agg(unidades=("Cantidad", "sum"))
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(grafica_pastel(por_genero, "Genero", "unidades", "Participación por género"))
    with c2:
        st.pyplot(grafica_pastel(por_categoria, "Categoria", "unidades", "Participación por categoría"))

    st.subheader("Productos con más unidades vendidas")
    top_productos = (df.groupby("Nombre_Producto", as_index=False)
                     .agg(unidades=("Cantidad", "sum"))
                     .nlargest(10, "unidades"))
    st.pyplot(grafica_barras(top_productos, "Nombre_Producto", "unidades",
                             "Top 10 de productos", "Unidades", horizontal=True))

    st.subheader("Ventas según día de la semana")
    orden_dias = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    por_dia = df.groupby("Dia_Semana", as_index=False).agg(unidades=("Cantidad", "sum"))
    por_dia["orden"] = por_dia["Dia_Semana"].map({d:i for i,d in enumerate(orden_dias)})
    por_dia = por_dia.sort_values("orden")
    st.pyplot(grafica_barras(por_dia, "Dia_Semana", "unidades",
                             "Unidades por día de la semana", "Unidades"))

    st.subheader("Distribución por tipo de día")
    dias = df.groupby("Tipo_Dia", as_index=False).agg(
        unidades=("Cantidad", "sum"), registros=("ID_Venta", "count")
    )
    d1, d2 = st.columns(2)
    with d1:
        st.pyplot(grafica_pastel(dias, "Tipo_Dia", "unidades", "Entre semana y fin de semana"))
    with d2:
        st.dataframe(dias, use_container_width=True, hide_index=True)
    st.caption("La clasificación entre semana/fin de semana se toma directamente del archivo limpio.")

    if es_admin:
        st.subheader("Resumen financiero por categoría")
        fin_cat = df.groupby("Categoria", as_index=False).agg(
            ingresos=(col_ing, "sum"), costos=("costo", "sum"), utilidad=(col_util, "sum")
        )
        st.dataframe(fin_cat, use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        xx = np.arange(len(fin_cat))
        ancho = .24
        ax.bar(xx-ancho, fin_cat["ingresos"], width=ancho, color=LAVANDA, label="Ingresos")
        ax.bar(xx, fin_cat["costos"], width=ancho, color=MALVA, label="Costos")
        ax.bar(xx+ancho, fin_cat["utilidad"], width=ancho, color=MORADO, label="Utilidad")
        ax.set_xticks(xx, fin_cat["Categoria"], rotation=20)
        ax.set_title("Comparación financiera por categoría")
        ax.set_ylabel("MXN simulados")
        ax.legend()
        ax.grid(axis="y", alpha=.18)
        fig.tight_layout()
        st.pyplot(fig)

# ---------------- Serie temporal ----------------
with tab_tiempo:
    st.subheader("Unidades vendidas por día")
    diario = df.groupby("Fecha", as_index=False).agg(unidades=("Cantidad", "sum"))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(diario["Fecha"], diario["unidades"], color=MORADO, marker="o", markersize=3)
    ax.set_title("Evolución diaria de unidades")
    ax.set_ylabel("Unidades")
    ax.grid(alpha=.2)
    fig.tight_layout()
    st.pyplot(fig)

    diario["promedio_movil_7d"] = diario["unidades"].rolling(7, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(diario["Fecha"], diario["unidades"], color=LAVANDA, alpha=.65, label="Unidades")
    ax.plot(diario["Fecha"], diario["promedio_movil_7d"], color=MORADO_OSCURO,
            linewidth=2.2, label="Promedio móvil de 7 días")
    ax.set_title("Promedio móvil de siete días")
    ax.set_ylabel("Unidades")
    ax.legend()
    ax.grid(alpha=.18)
    fig.tight_layout()
    st.pyplot(fig)

    diario_semana = diario.set_index("Fecha")["unidades"].resample("W").sum().reset_index()
    st.pyplot(grafica_barras(diario_semana.assign(Semana=diario_semana["Fecha"].dt.strftime("%d %b")),
                             "Semana", "unidades", "Unidades acumuladas por semana", "Unidades"))

    st.write(
        f"En el periodo filtrado se registraron {int(diario['unidades'].sum())} unidades "
        f"en {len(diario)} días con actividad. El promedio diario fue "
        f"{diario['unidades'].mean():.2f} unidades y la mediana {diario['unidades'].median():.2f}."
    )
    if es_admin:
        diario_ing = df.groupby("Fecha", as_index=False).agg(ingresos=(col_ing, "sum"))
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(diario_ing["Fecha"], diario_ing["ingresos"], color=MALVA, marker="o", markersize=3)
        ax.set_title("Ingresos diarios simulados")
        ax.set_ylabel("MXN")
        ax.grid(alpha=.2)
        fig.tight_layout()
        st.pyplot(fig)

# ---------------- Descriptiva ----------------
with tab_desc:
    st.subheader("Estadística descriptiva de unidades por registro")
    x = df["Cantidad"].dropna()
    resumen = pd.DataFrame({
        "Medida": ["Registros", "Media", "Mediana", "Desviación estándar",
                   "Mínimo", "Máximo", "Rango", "Q1", "Q3"],
        "Valor": [len(x), x.mean(), x.median(), x.std(ddof=1),
                  x.min(), x.max(), x.max() - x.min(), x.quantile(.25), x.quantile(.75)]
    })
    st.dataframe(resumen.round(3), use_container_width=True, hide_index=True)

    q1, q3 = x.quantile(.25), x.quantile(.75)
    iqr = q3 - q1
    li, ls = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    atipicos = df[(df["Cantidad"] < li) | (df["Cantidad"] > ls)]

    izq, der = st.columns(2)
    with izq:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(x, bins="auto", color=LAVANDA, edgecolor=MORADO_OSCURO)
        ax.set_title("Histograma de cantidades")
        ax.set_xlabel("Cantidad por registro")
        ax.set_ylabel("Frecuencia")
        fig.tight_layout()
        st.pyplot(fig)
    with der:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.boxplot(x, patch_artist=True, boxprops={"facecolor": LILA_MEDIO},
                   medianprops={"color": MORADO_OSCURO, "linewidth": 2})
        ax.set_title("Diagrama de caja")
        ax.set_ylabel("Cantidad")
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Comparación de cantidades por corte")
    cortes_validos = [g["Cantidad"].dropna().values for _, g in df.groupby("Corte") if len(g)]
    nombres_cortes = [str(n) for n, g in df.groupby("Corte") if len(g)]
    if cortes_validos:
        fig, ax = plt.subplots(figsize=(9, 4))
        bp = ax.boxplot(
            cortes_validos, tick_labels=nombres_cortes, patch_artist=True,
            flierprops={"marker": "o", "markerfacecolor": LAVANDA,
                        "markeredgecolor": MORADO, "markersize": 4},
            medianprops={"color": MORADO_OSCURO, "linewidth": 2},
            whiskerprops={"color": MALVA}, capprops={"color": MALVA}
        )
        for caja in bp["boxes"]:
            caja.set_facecolor(LILA_MEDIO)
            caja.set_edgecolor(MORADO)
        ax.set_title("Distribución de unidades por corte")
        ax.set_ylabel("Cantidad por registro")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=.18)
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Promedio y dispersión por género")
    genero_stats = df.groupby("Genero")["Cantidad"].agg(["mean", "std", "median"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    xx = np.arange(len(genero_stats))
    ax.bar(xx, genero_stats["mean"], color=[LAVANDA, MORADO, MALVA][:len(xx)])
    ax.set_xticks(xx, genero_stats["Genero"])
    ax.set_ylabel("Unidades promedio por registro")
    ax.set_title("Promedio de unidades por género")
    ax.grid(axis="y", alpha=.18)
    fig.tight_layout()
    st.pyplot(fig)
    st.dataframe(genero_stats.round(2), use_container_width=True, hide_index=True)

    st.write(
        f"Con el criterio de Tukey (1.5 × RIC), los límites son {li:.2f} y {ls:.2f}. "
        f"Se identificaron {len(atipicos)} registros fuera de esos límites. "
        "Un valor atípico es una observación para revisar, no un error que deba eliminarse automáticamente."
    )
    if len(atipicos):
        columnas = ["ID_Venta", "Fecha", "Nombre_Producto", "Cantidad"]
        st.dataframe(atipicos[columnas], use_container_width=True, hide_index=True)

# ---------------- Inferencia ----------------
with tab_inf:
    st.subheader("Comparación de unidades: entre semana y fin de semana")
    diario_tipo = df.groupby(["Fecha", "Tipo_Dia"], as_index=False).agg(unidades=("Cantidad", "sum"))
    grupos = {
        nombre: parte["unidades"].to_numpy()
        for nombre, parte in diario_tipo.groupby("Tipo_Dia")
    }
    if "Entre semana" in grupos and "Fin de semana" in grupos:
        g1, g2 = grupos["Entre semana"], grupos["Fin de semana"]
        if len(g1) > 1 and len(g2) > 1:
            prueba = stats.ttest_ind(g1, g2, equal_var=False)
            diferencia = g1.mean() - g2.mean()
            se = np.sqrt(g1.var(ddof=1)/len(g1) + g2.var(ddof=1)/len(g2))
            df_w = (g1.var(ddof=1)/len(g1) + g2.var(ddof=1)/len(g2))**2 / (
                (g1.var(ddof=1)/len(g1))**2/(len(g1)-1)
                + (g2.var(ddof=1)/len(g2))**2/(len(g2)-1)
            )
            tcrit = stats.t.ppf(.975, df_w)
            st.write("Hipótesis nula: las medias diarias de unidades son iguales. "
                     "Hipótesis alternativa: las medias diarias son diferentes.")
            a, b, c = st.columns(3)
            a.metric("Media entre semana", f"{g1.mean():.2f}")
            b.metric("Media fin de semana", f"{g2.mean():.2f}")
            c.metric("Valor p (bilateral)", f"{prueba.pvalue:.4f}")
            st.write(
                f"Diferencia de medias (entre semana − fin de semana): {diferencia:.2f}. "
                f"IC del 95% aproximado: [{diferencia - tcrit*se:.2f}, {diferencia + tcrit*se:.2f}]."
            )
            fig, ax = plt.subplots(figsize=(6, 3.5))
            medias = [g1.mean(), g2.mean()]
            errores = [
                stats.sem(g1) * stats.t.ppf(.975, len(g1)-1),
                stats.sem(g2) * stats.t.ppf(.975, len(g2)-1)
            ]
            ax.bar(["Entre semana", "Fin de semana"], medias,
                   color=[LAVANDA, MORADO], yerr=errores, capsize=6,
                   error_kw={"ecolor": MORADO_OSCURO})
            ax.set_ylabel("Unidades promedio por día")
            ax.set_title("Comparación de medias con IC del 95%")
            ax.grid(axis="y", alpha=.18)
            fig.tight_layout()
            st.pyplot(fig)
            st.caption(
                "Se usa t de Welch sobre totales diarios para no tratar cada línea de venta como "
                "un día independiente. Aun así, los días pueden tener dependencia temporal; "
                "el resultado es exploratorio y no demuestra causalidad."
            )
        else:
            st.info("No hay suficientes días en ambos grupos para realizar la prueba.")
    else:
        st.info("Los filtros deben incluir ambos tipos de día para realizar la comparación.")

    st.subheader("Regresión lineal simple: tendencia temporal")
    tendencia = df.groupby("Fecha", as_index=False).agg(unidades=("Cantidad", "sum")).sort_values("Fecha")
    tendencia["indice_dia"] = np.arange(1, len(tendencia) + 1)
    if len(tendencia) >= 3:
        reg = stats.linregress(tendencia["indice_dia"], tendencia["unidades"])
        st.write(
            f"Pendiente: {reg.slope:.4f} unidades por día; intercepto: {reg.intercept:.3f}; "
            f"Pearson r: {reg.rvalue:.4f}; R²: {reg.rvalue**2:.4f}; p: {reg.pvalue:.4f}."
        )
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.scatter(tendencia["indice_dia"], tendencia["unidades"], color=LAVANDA, label="Días")
        ax.plot(tendencia["indice_dia"], reg.intercept + reg.slope*tendencia["indice_dia"],
                color=MORADO_OSCURO, label="Recta estimada")
        ax.set_xlabel("Índice de día")
        ax.set_ylabel("Unidades")
        ax.legend()
        ax.grid(alpha=.2)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption(
            "La regresión describe una asociación lineal dentro del periodo seleccionado. "
            "No prueba que el tiempo cause cambios en las ventas. La autocorrelación y los "
            "supuestos del modelo deben revisarse antes de generalizar."
        )

# ---------------- Escenarios ----------------
with tab_esc:
    st.subheader("Comparación de precios")
    ent = ventas[(ventas["Genero"] == "Dama") & (ventas["Corte"] == "Entubado")]
    resto = ventas.drop(ent.index)
    unidades_ent = int(ent["Cantidad"].sum())
    costo_ent = float(ent["costo"].sum())
    unidades_total = int(ventas["Cantidad"].sum())
    habitual_ing = float(ventas["ing1"].sum())
    promo_ing = float(ventas["ing2"].sum())
    habitual_util = float(ventas["util1"].sum())
    promo_util = float(ventas["util2"].sum())

    st.write(
        "El escenario promocional cambia únicamente el precio del pantalón entubado de dama "
        "de $400 a $380. Los demás productos conservan su precio habitual."
    )
    comparacion = pd.DataFrame({
        "Escenario": ["Precio habitual", "Promoción entubado dama"],
        "Ingresos simulados": [habitual_ing, promo_ing],
        "Costos simulados": [float(ventas["costo"].sum())]*2,
        "Utilidad bruta simulada": [habitual_util, promo_util]
    })
    if es_admin:
        st.dataframe(comparacion.style.format({
            "Ingresos simulados": "${:,.2f}",
            "Costos simulados": "${:,.2f}",
            "Utilidad bruta simulada": "${:,.2f}"
        }), use_container_width=True, hide_index=True)
        st.metric("Diferencia de ingresos", moneda(promo_ing - habitual_ing))
        st.metric("Diferencia de utilidad", moneda(promo_util - habitual_util))
        fig, ax = plt.subplots(figsize=(7, 4))
        posiciones = np.arange(2)
        ax.bar(posiciones-.18, [habitual_ing, promo_ing], width=.36,
               color=[LAVANDA, MORADO], label="Ingresos")
        ax.bar(posiciones+.18, [habitual_util, promo_util], width=.36,
               color=[MALVA, "#8B5CF6"], label="Utilidad bruta")
        ax.set_xticks(posiciones, ["Precio habitual", "Promoción"])
        ax.set_ylabel("MXN simulados")
        ax.set_title("Ingresos y utilidad por escenario")
        ax.legend()
        ax.grid(axis="y", alpha=.18)
        fig.tight_layout()
        st.pyplot(fig)

    if unidades_ent > 0:
        costo_promedio = costo_ent / unidades_ent
        margen_unitario = 380 - costo_promedio
        perdida_ingreso = habitual_ing - promo_ing
        unidades_extra_ing = int(np.ceil(perdida_ingreso / 380)) if perdida_ingreso > 0 else 0
        diferencia_util = habitual_util - promo_util
        unidades_extra_util = int(np.ceil(diferencia_util / margen_unitario)) if diferencia_util > 0 and margen_unitario > 0 else 0
        st.markdown("**Punto de equilibrio estimado**")
        st.write(
            f"Con el volumen registrado, la reducción de ingresos equivale a "
            f"{moneda(perdida_ingreso)}. Para recuperar ese ingreso al precio de $380, "
            f"se necesitarían aproximadamente {unidades_extra_ing} unidades adicionales."
        )
        st.write(
            f"Usando el costo promedio ponderado observado en el archivo ({moneda(costo_promedio)}), "
            f"el margen unitario estimado a $380 sería {moneda(margen_unitario)}. "
            f"Para recuperar la utilidad bruta simulada se necesitarían aproximadamente "
            f"{unidades_extra_util} unidades adicionales, suponiendo que se mantiene la misma mezcla de marcas."
        )
        st.caption("Estos cálculos son escenarios matemáticos, no una predicción de demanda.")
        precio = st.slider("Precio promocional hipotético", 350, 400, 380, 5)
        incremento = st.slider("Incremento hipotético de unidades de entubado (%)", 0, 60, 10, 5)
        nuevas_unidades = unidades_ent * (1 + incremento/100)
        ingreso_sim = float(resto["ing1"].sum()) + nuevas_unidades * precio
        utilidad_sim = float(resto["util1"].sum()) + nuevas_unidades * (precio - costo_promedio)
        if es_admin:
            z1, z2, z3 = st.columns(3)
            z1.metric("Ingresos hipotéticos", moneda(ingreso_sim))
            z2.metric("Utilidad hipotética", moneda(utilidad_sim))
            z3.metric("Unidades entubado", f"{nuevas_unidades:.1f}")
        st.caption(
            "El simulador supone que el costo promedio y la mezcla de marcas se mantienen "
            "constantes; no estima elasticidad ni garantiza que el aumento de volumen ocurra."
        )

# ---------------- Inventario ----------------
with tab_inv:
    st.subheader("Inventario por género y corte")
    inv = catalogo.groupby(["Genero", "Corte"], as_index=False).agg(
        stock_inicial=("Stock_Inicial", "sum"),
        entradas=("entradas_calc", "sum"),
        vendidas=("vendidas_calc", "sum"),
        stock_final=("stock_final_calc", "sum")
    )
    st.dataframe(inv, use_container_width=True, hide_index=True)
    st.subheader("Productos con mayor existencia final")
    top_stock = catalogo.nlargest(12, "stock_final_calc")[
        ["Nombre_Producto", "stock_final_calc"]
    ]
    st.pyplot(grafica_barras(top_stock, "Nombre_Producto", "stock_final_calc",
                             "Top 12 de productos por stock final", "Piezas", horizontal=True))

    st.subheader("Stock inicial frente a unidades vendidas")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(catalogo["Stock_Inicial"], catalogo["vendidas_calc"],
               color=LAVANDA, edgecolor=MORADO, alpha=.8)
    ax.set_xlabel("Stock inicial")
    ax.set_ylabel("Unidades vendidas")
    ax.set_title("Relación entre inventario inicial y ventas")
    ax.grid(alpha=.18)
    fig.tight_layout()
    st.pyplot(fig)

    st.caption(
        "El inventario se obtiene de las columnas calculadas del catálogo. Los valores NaN "
        "de las columnas originales de movimientos no se sustituyen por ceros sin respaldo; "
        "se muestran los campos *_calc que sí contienen los cálculos."
    )
    criticos = catalogo[catalogo["stock_final_calc"] <= 3].copy()
    st.subheader(f"Productos con stock crítico (3 piezas o menos): {len(criticos)}")
    cols_inv = ["ID_Producto", "Nombre_Producto", "stock_final_calc"]
    st.dataframe(
        criticos[cols_inv].sort_values("stock_final_calc"),
        use_container_width=True, hide_index=True
    )

# ---------------- K-means ----------------
with tab_km:
    st.subheader("Segmentación de productos mediante K-means")
    st.write(
        "Se agrupan los productos del catálogo según unidades vendidas, ingresos y utilidad "
        "del escenario habitual. Las variables se estandarizan antes de aplicar K-means."
    )
    base_resumen = catalogo[["ID_Producto"]].merge(
        ventas.groupby("ID_Producto").agg(
            unidades=("Cantidad", "sum"), ingresos=("ing1", "sum"), utilidad=("util1", "sum")
        ).reset_index(),
        on="ID_Producto", how="left"
    ).fillna(0)
    n_productos = len(base_resumen)
    max_k = min(6, n_productos - 1)
    if max_k >= 2:
        puntajes = []
        for k in range(2, max_k + 1):
            _, sil = calcular_kmeans(catalogo, ventas, k)
            puntajes.append({"k": k, "Silueta": sil})
        tabla_silueta = pd.DataFrame(puntajes)
        mejor_k = int(tabla_silueta.loc[tabla_silueta["Silueta"].idxmax(), "k"])
        st.dataframe(tabla_silueta.round(4), use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(tabla_silueta["k"], tabla_silueta["Silueta"],
                color=MORADO, marker="o", linewidth=2)
        ax.axvline(mejor_k, color=MALVA, linestyle="--", label=f"Mejor k: {mejor_k}")
        ax.set_xlabel("Número de clusters (k)")
        ax.set_ylabel("Coeficiente de silueta")
        ax.set_title("Evaluación de k mediante silueta")
        ax.legend()
        ax.grid(alpha=.18)
        fig.tight_layout()
        st.pyplot(fig)
        k_sel = st.slider("Selecciona el número de clusters", 2, max_k, mejor_k)
        km, sil = calcular_kmeans(catalogo, ventas, k_sel)
        st.metric("Coeficiente de silueta", f"{sil:.4f}")
        km["Segmento"] = km["cluster"].apply(lambda n: f"Grupo {n+1}")
        perfil = km.groupby("Segmento", as_index=False).agg(
            productos=("ID_Producto", "count"),
            unidades=("unidades", "sum"),
            ingresos=("ingresos", "sum"),
            utilidad=("utilidad", "sum")
        )
        if es_admin:
            st.dataframe(perfil, use_container_width=True, hide_index=True)
        else:
            st.dataframe(perfil[["Segmento", "productos", "unidades"]], use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(perfil["Segmento"], perfil["productos"],
               color=[LAVANDA, MORADO, MALVA, "#C4B5FD", "#8B5CF6", "#D8B4FE"][:len(perfil)])
        ax.set_title("Cantidad de productos por grupo")
        ax.set_ylabel("Número de productos")
        ax.grid(axis="y", alpha=.18)
        fig.tight_layout()
        st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        paleta = [LAVANDA, MORADO, MALVA, "#C4B5FD", "#8B5CF6", "#D8B4FE"]
        for grupo in sorted(km["cluster"].unique()):
            parte = km[km["cluster"] == grupo]
            ax.scatter(parte["unidades"], parte["ingresos"], s=55,
                       color=paleta[grupo % len(paleta)], label=f"Grupo {grupo+1}",
                       edgecolor=BLANCO, linewidth=.6)
        ax.set_xlabel("Unidades vendidas")
        ax.set_ylabel("Ingresos simulados (MXN)")
        ax.set_title("Productos agrupados por K-means")
        ax.legend()
        ax.grid(alpha=.18)
        fig.tight_layout()
        st.pyplot(fig)

        st.caption(
            "Los números de grupo son etiquetas técnicas y no significan por sí mismos "
            "alto, medio o bajo desempeño. La interpretación se realiza comparando el perfil "
            "de cada grupo. La silueta ayuda a evaluar separación, pero no determina por sí sola "
            "que una segmentación sea comercialmente correcta."
        )
        seleccion = st.selectbox("Consultar productos", sorted(km["Segmento"].unique()))
        subset = km[km["Segmento"] == seleccion].sort_values("unidades", ascending=False)
        columnas = ["ID_Producto", "Nombre_Producto", "unidades"]
        if es_admin:
            columnas += ["ingresos", "utilidad"]
        st.dataframe(subset[columnas], use_container_width=True, hide_index=True)
    else:
        st.info("No hay suficientes productos para realizar K-means.")

# ---------------- Datos y metodología ----------------
with tab_datos:
    st.subheader("Origen y estructura de los archivos")
    a, b = st.columns(2)
    a.metric("Registros de ventas", f"{len(ventas):,}")
    b.metric("Productos en catálogo", f"{len(catalogo):,}")
    st.write(
        f"Periodo cubierto: {ventas['Fecha'].min().date()} al {ventas['Fecha'].max().date()}. "
        f"Unidades registradas: {int(ventas['Cantidad'].sum()):,}. "
        f"Tickets distintos: {ventas['ID_Venta'].nunique():,}."
    )
    st.subheader("Revisión de valores faltantes")
    faltantes_v = ventas.isna().sum()
    faltantes_c = catalogo.isna().sum()
    faltantes = pd.DataFrame({
        "Archivo": ["Ventas"]*len(faltantes_v) + ["Catálogo"]*len(faltantes_c),
        "Columna": list(faltantes_v.index) + list(faltantes_c.index),
        "Valores faltantes": list(faltantes_v.values) + list(faltantes_c.values)
    })
    st.dataframe(faltantes[ faltantes["Valores faltantes"] > 0 ],
                 use_container_width=True, hide_index=True)
    st.write(
        "La columna Corte con valor N/A (no aplica) en accesorios es una categoría válida, "
        "no un dato faltante. En el catálogo, las columnas de movimientos originales pueden "
        "estar vacías; para el inventario se utilizan las columnas *_calc."
    )
    st.subheader("Muestra de datos")
    vista = ventas.copy()
    if not es_admin:
        vista = vista.drop(columns=[c for c in FINANCIERAS if c in vista.columns], errors="ignore")
    st.dataframe(vista.head(30), use_container_width=True, hide_index=True)
    st.caption(
        "Los identificadores de clientes y vendedores están seudonimizados. "
        "No se publica información personal identificable ni se ofrece descarga del archivo crudo."
    )

st.divider()
st.caption(
    "Proyecto académico · Resultados descriptivos y escenarios calculados desde los archivos CSV. "
    "Las conclusiones deben interpretarse considerando el carácter simulado de las ventas y los costos."
)
