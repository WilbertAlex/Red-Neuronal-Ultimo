# =========================
# Main.py - Clasificador de Imágenes
# =========================

import io
import os
import time
import typing as t
from datetime import datetime

import numpy as np
import cv2
import requests
import streamlit as st
from streamlit_lottie import st_lottie
from PIL import Image

# --- Importaciones seguras de Keras/TensorFlow ---
try:
    import tensorflow as tf
    TF_BACKEND = "tensorflow"
    _keras = tf.keras
except Exception:
    import keras as _keras
    TF_BACKEND = "keras"

# --- Importaciones del paquete Libs ---
from Libs import Activation as activation
from Libs import Dense as layer
from Libs import Optimizer as optimization
from Libs import Model as NNModel
from Libs import Accuracy as accuracy

# =========================
# CONFIGURACIÓN DE RUTAS
# =========================
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "Model")
VEHICLES_DIR = os.path.join(MODEL_DIR, "Vehicles/Vehicles_200epochs_adamW.keras")

# =========================
# CONSTANTES
# =========================
UNKNOWN_THRESHOLD = 0.8  # Umbral de confianza (80%)
DEFAULT_IMAGE_SIZE = (180, 180)

# =========================
# FUNCIONES AUXILIARES
# =========================

def pick_label_or_unknown(probs: np.ndarray, labels: list[str], threshold: float = UNKNOWN_THRESHOLD):
    """
    Determina la etiqueta predicha o 'unknown' si la confianza es baja.
    
    Args:
        probs: Array de probabilidades
        labels: Lista de etiquetas posibles
        threshold: Umbral mínimo de confianza
        
    Returns:
        (índice_predicción, confianza, nombre_mostrar)
    """
    pred_idx = int(np.argmax(probs))
    conf = float(probs[pred_idx])
    display_name = "unknown" if conf < threshold else labels[pred_idx]
    return pred_idx, conf, display_name


@st.cache_resource(show_spinner=False)
def load_keras_model_any(model_path: str, custom_objects: dict | None = None):
    """
    Carga un modelo Keras desde archivo (.keras, .h5 o SavedModel).
    
    Args:
        model_path: Ruta al archivo del modelo
        custom_objects: Objetos personalizados necesarios para cargar el modelo
        
    Returns:
        Modelo cargado
        
    Raises:
        FileNotFoundError: Si no se encuentra el modelo
        RuntimeError: Si no se puede cargar el modelo
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"❌ No se encontró el modelo: {model_path}\n"
            f"Directorio actual: {os.getcwd()}\n"
            f"Directorio del modelo: {os.path.abspath(os.path.dirname(model_path))}"
        )
    
    try:
        return _keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)
    except Exception as e:
        ver = getattr(tf, "__version__", getattr(_keras, "__version__", "desconocido"))
        raise RuntimeError(
            f"❌ Error al cargar el modelo.\n"
            f"Backend: {TF_BACKEND} | Versión: {ver}\n"
            f"Ruta: {model_path}\n"
            f"Detalle: {type(e).__name__}: {e}"
        )


def _model_has_rescaling(model) -> bool:
    """Verifica si el modelo tiene una capa de reescalado."""
    for layer in model.layers:
        if layer.__class__.__name__.lower() == "rescaling":
            return True
    return False


def _softmax_safe(x: np.ndarray) -> np.ndarray:
    """Calcula softmax de forma segura evitando overflow."""
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def predict_keras_bytes(model, raw_bytes: bytes, target_size=None, normalize=None):
    """
    Realiza predicción sobre una imagen desde bytes.
    
    Args:
        model: Modelo Keras cargado
        raw_bytes: Bytes de la imagen
        target_size: Tamaño objetivo (opcional)
        normalize: Si normalizar o no (opcional, se detecta automáticamente)
        
    Returns:
        (índice_predicción, array_probabilidades)
    """
    # 1. Cargar y convertir imagen
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    
    # 2. Determinar tamaño de entrada del modelo
    H = model.input_shape[1] if len(model.input_shape) > 1 else None
    W = model.input_shape[2] if len(model.input_shape) > 2 else None
    
    if H is None or W is None or H <= 0 or W <= 0:
        H, W = target_size if target_size else DEFAULT_IMAGE_SIZE
    
    img = img.resize((W, H))
    
    # 3. Convertir a array y normalizar
    arr = np.asarray(img).astype("float32")
    
    if normalize is None:
        normalize = not _model_has_rescaling(model)
    
    if normalize:
        arr = arr / 255.0
    
    batch = np.expand_dims(arr, 0)
    
    # 4. Realizar predicción
    out = np.asarray(model.predict(batch, verbose=0)).squeeze()
    
    # 5. Convertir a probabilidades si es necesario
    if (out.ndim == 1 and out.size > 1 and 
        0.0 <= out.min() and out.max() <= 1.0 and 
        abs(out.sum() - 1.0) < 1e-3):
        probs = out
    else:
        probs = _softmax_safe(out)
    
    pred_idx = int(np.argmax(probs))
    return pred_idx, probs


def align_labels(user_labels: list[str], num_classes: int, prefix: str) -> list[str]:
    """
    Ajusta la lista de etiquetas al número de clases del modelo.
    
    Args:
        user_labels: Etiquetas proporcionadas por el usuario
        num_classes: Número de clases del modelo
        prefix: Prefijo para clases generadas automáticamente
        
    Returns:
        Lista de etiquetas ajustada
    """
    labels = list(user_labels)
    
    if len(labels) < num_classes:
        # Rellenar con etiquetas automáticas
        labels += [f"{prefix}_{i}" for i in range(len(labels), num_classes)]
    elif len(labels) > num_classes:
        # Truncar etiquetas sobrantes
        labels = labels[:num_classes]
    
    return labels


def load_lottie_url(url: str):
    """Carga una animación Lottie desde una URL."""
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"❌ Error al cargar animación: {e}")
        return None


# =========================
# CONFIGURACIÓN DE PÁGINA
# =========================
st.set_page_config(
    page_title="Clasificador de Imágenes",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ocultar navegación por defecto
st.markdown(
    "<style>[data-testid='stSidebarNav']{display:none;}</style>",
    unsafe_allow_html=True
)

# Estilos personalizados
st.markdown("""
<style>
    /* Estilo para los botones principales */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    /* Estilo para las tarjetas de contenido */
    .content-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1rem;
    }
    
    /* Estilo para métricas */
    .metric-container {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# SIDEBAR
# =========================
st.sidebar.image("UI Images/Sidebar Images/imagen-Fondo.jpg")
st.sidebar.title("📋 Menú Principal")
page = st.sidebar.radio(
    "Navegar a:",
    ["🏠 Inicio"],
    key="main_nav"
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Backend:** {TF_BACKEND.upper()}")
st.sidebar.markdown(f"**Versión:** 1.0.0")

# =========================
# SISTEMA DE RUTAS
# =========================
if "route" not in st.session_state:
    st.session_state.route = "home"


def go(route: str):
    """Cambia la ruta actual de la aplicación."""
    st.session_state.route = route


# =========================
# PÁGINA: INICIO
# =========================
def render_home():
    """Renderiza la página de inicio."""
    
    # Título principal con estilo
    st.markdown("""
        <div style='text-align: center; padding: 2rem 0;'>
            <h1 style='
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 3.5rem;
                font-weight: 800;
                margin-bottom: 1rem;
            '>
                🤖 Clasificador de Imágenes con 
            </h1>
            <p style='font-size: 1.2rem; color: #666;'>
                Tecnología avanzada de reconocimiento de imágenes
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Diseño de dos columnas
    col_left, col_right = st.columns([7, 5], gap="large")
    
    # COLUMNA IZQUIERDA: Animación
    with col_left:
        lottie_ai = load_lottie_url(
            "https://lottie.host/957718f1-7d87-44b2-9d34-c194a07a2484/v6iSCPW5DN.json"
        )
        if lottie_ai:
            st_lottie(lottie_ai, height=520, key="home_robot")
    
    # COLUMNA DERECHA: Opciones
    with col_right:
        st.markdown("<div style='max-width: 520px; margin-left: auto;'>", unsafe_allow_html=True)
        
        # Tarjeta de Vehículos
        with st.container(border=True):
            st.markdown("""
                <div style='text-align: center; padding: 1rem 0;'>
                    <h2 style='color: #667eea; margin-bottom: 0.5rem;'>
                        🚌🛫 Vehículos
                    </h2>
                    <p style='color: #666; font-size: 1.1rem;'>
                        Clasificación inteligente de vehículos
                    </p>
                    <p style='color: #888; font-size: 0.9rem;'>
                        Identifica: barcos, buses, aviones, tanques, trenes y más
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            st.button(
                "🚀 Ir a Clasificador de Vehículos",
                use_container_width=True,
                type="primary",
                on_click=go,
                args=("vehicles",)
            )
        
        # Información adicional
        st.info("💡 **Consejo:** Sube imágenes claras para mejores resultados")
        
        st.markdown("</div>", unsafe_allow_html=True)


# =========================
# PÁGINA: VEHÍCULOS
# =========================
def render_vehicles():
    """Renderiza la página de clasificación de vehículos."""
    
    # Encabezado
    col1, col2 = st.columns([8, 2])
    with col1:
        st.markdown("""
            <h1 style='color: #667eea;'>
                🚌🛫 Clasificador de Vehículos
            </h1>
        """, unsafe_allow_html=True)
    with col2:
        st.button("← Volver", on_click=go, args=("home",), type="secondary")
    
    st.markdown("---")
    
    # Etiquetas de clasificación
    labels_vehicles = ['barco', 'bus', 'otro', 'avión', 'tanque', 'tren']
    model_path = VEHICLES_DIR
    
    # Área de carga de imagen
    st.markdown("### 📤 Cargar Imagen")
    uploaded = st.file_uploader(
        "Selecciona una imagen de vehículo",
        type=["png", "jpg", "jpeg"],
        help="Formatos soportados: PNG, JPG, JPEG"
    )
    
    if uploaded:
        # Mostrar imagen cargada
        col_img, col_info = st.columns([1, 2])
        
        with col_img:
            raw_bytes = uploaded.getvalue()
            st.image(
                io.BytesIO(raw_bytes),
                caption="📷 Imagen cargada",
                width=300
            )
        
        with col_info:
            st.markdown("### 📊 Información de la imagen")
            st.markdown(f"**Nombre:** {uploaded.name}")
            st.markdown(f"**Tamaño:** {len(raw_bytes) / 1024:.2f} KB")
            st.markdown(f"**Tipo:** {uploaded.type}")
            
            # Botón de predicción
            if st.button("🔮 Realizar Predicción", type="primary", use_container_width=True):
                with st.spinner("🤖 Analizando imagen..."):
                    # Cargar modelo
                    model = load_keras_model_any(model_path)
                    
                    # Realizar predicción
                    t0 = time.time()
                    pred_idx, probs = predict_keras_bytes(model, raw_bytes)
                    dt = (time.time() - t0) * 1000
                    
                    # Ajustar etiquetas
                    num_classes = len(probs)
                    display_labels = align_labels(labels_vehicles, num_classes, "clase")
                    
                    # Determinar resultado con umbral
                    _, conf, display_name = pick_label_or_unknown(probs, display_labels)
                
                # Mostrar resultados
                st.markdown("---")
                st.markdown("### 🎯 Resultados de la Predicción")
                
                # Resultado principal
                if display_name != "unknown":
                    st.success(f"✅ **Predicción:** {display_name.upper()}")
                else:
                    st.warning("⚠️ **Predicción:** No identificado (confianza baja)")
                
                # Métricas
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.metric("Confianza", f"{conf*100:.2f}%")
                with col_m2:
                    st.metric("Latencia", f"{dt:.2f} ms")
                
                # Top 3 predicciones
                st.markdown("#### 🏆 Top 3 Predicciones:")
                for rank, idx in enumerate(np.argsort(-probs)[:3], 1):
                    confidence = probs[idx] * 100
                    label = display_labels[idx]
                    
                    # Barra de progreso visual
                    st.markdown(f"**#{rank}. {label.capitalize()}**")
                    st.progress(float(probs[idx]))
                    st.caption(f"Confianza: {confidence:.2f}%")


# =========================
# ROUTER PRINCIPAL
# =========================
if page == "🏠 Inicio":
    route = st.session_state.route
    
    if route == "home":
        render_home()
    elif route == "vehicles":
        render_vehicles()
    
    # Pie de página
    st.markdown("---")
    current_year = datetime.now().year
    st.markdown(f"""
        
    """, unsafe_allow_html=True)