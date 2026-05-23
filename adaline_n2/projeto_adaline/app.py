from flask import Flask, request, jsonify, render_template
import numpy as np
import cv2
import base64
import sys, os, time
from io import BytesIO

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from treino import TreinadorOneVsAll
from processamento import binarizar_e_redimensionar, pipeline_completo
from extracao import extrair_caracteristicas
from avaliacao import calcular_acuracia

app = Flask(__name__)

# Estado global da rede (reutilizável entre treinos)
estado = {
    "treinador": None,
    "modelos": None,
    "X_treino": None,
    "y_treino": None,
    "acuracia": None,
    "eta": 0.0005,
    "epocas": 150,
    "historico_erro": [],   # erro médio por época (média dos 26 neurônios)
}

def _treinar(eta, epocas):
    t = TreinadorOneVsAll(taxa_aprendizado=eta, epocas=epocas)
    X, y = t.preparar_dados()
    modelos = t.treinar_rede(X, y)
    acuracia = calcular_acuracia(modelos, X, y)

    # Erro médio por época (média de todos os neurônios)
    max_ep = max(len(m.erros) for m in modelos.values())
    historico = []
    for ep in range(max_ep):
        vals = [m.erros[ep] for m in modelos.values() if ep < len(m.erros)]
        historico.append(round(float(np.mean(vals)), 6))

    estado.update({
        "treinador": t,
        "modelos": modelos,
        "X_treino": X,
        "y_treino": y,
        "acuracia": round(acuracia, 2),
        "eta": eta,
        "epocas": epocas,
        "historico_erro": historico,
    })
    return acuracia, historico

# Treino inicial ao subir o servidor
print("Treinando rede Adaline (configuração padrão)...")
_treinar(0.0005, 150)
print(f"Pronta! Acurácia: {estado['acuracia']}%")

# ── ROTAS ──

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/treinar', methods=['POST'])
def treinar():
    dados = request.json
    eta    = float(dados.get('eta', 0.0005))
    epocas = int(dados.get('epocas', 150))

    # Validações
    if not (0.00001 <= eta <= 1.0):
        return jsonify({'erro': 'Taxa de aprendizado deve estar entre 0.00001 e 1.0'}), 400
    if not (10 <= epocas <= 1000):
        return jsonify({'erro': 'Épocas deve estar entre 10 e 1000'}), 400

    inicio = time.time()
    acuracia, historico = _treinar(eta, epocas)
    tempo = round(time.time() - inicio, 2)

    return jsonify({
        'acuracia': acuracia,
        'historico_erro': historico,
        'epocas': epocas,
        'eta': eta,
        'tempo_segundos': tempo,
    })

@app.route('/predict', methods=['POST'])
def predict():
    if estado['modelos'] is None:
        return jsonify({'erro': 'Rede não treinada ainda.'}), 400
    try:
        data = request.json['image']
        img_data = base64.b64decode(data.split(',')[1])
        nparr = np.frombuffer(img_data, np.uint8)
        img_cv2 = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

        passos_pipeline, vetor = pipeline_completo(img_cv2)

        maior_ativacao = -float('inf')
        letra_prevista = None
        ativacoes = {}

        for letra, modelo in estado['modelos'].items():
            at = float(np.dot(vetor, modelo.w) + modelo.b)
            ativacoes[letra] = round(at, 4)
            if at > maior_ativacao:
                maior_ativacao = at
                letra_prevista = letra

        modelo_vencedor = estado['modelos'][letra_prevista]
        t_bipolar = np.where(estado['y_treino'] == letra_prevista, 1, -1)
        idx = np.where(estado['y_treino'] == letra_prevista)[0][0]
        lms_passo = modelo_vencedor.passo_a_passo(estado['X_treino'][idx], t_bipolar[idx])

        top5 = sorted(ativacoes.items(), key=lambda x: x[1], reverse=True)[:5]

        return jsonify({
            'letra': letra_prevista,
            'ativacao': round(maior_ativacao, 4),
            'top5': top5,
            'pipeline': passos_pipeline,
            'lms': lms_passo,
            'acuracia_base': estado['acuracia'],
        })
    except Exception as e:
        import traceback
        return jsonify({'erro': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/exemplos')
def exemplos():
    """
    Retorna imagens base64 de cada letra em cada fonte disponível.
    Formato: { fontes: ['Arial', ...], letras: 'ABC...', imagens: { 'Arial': { 'A': 'data:image/png;base64,...' } } }
    """
    from PIL import Image, ImageDraw, ImageFont

    FONTES = [
        ("Arial",           ["arial.ttf", "Arial.ttf"]),
        ("Times New Roman", ["times.ttf", "Times New Roman.ttf", "timesnewroman.ttf"]),
        ("Calibri",         ["calibri.ttf", "Calibri.ttf"]),
        ("Verdana",         ["verdana.ttf", "Verdana.ttf"]),
        ("Courier",         ["cour.ttf", "Courier New.ttf", "courier.ttf"]),
    ]

    ALFABETO = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    TAMANHO  = 64   # px da imagem gerada
    FONTE_PT = 52   # tamanho da letra

    def carregar_fonte(candidatos, tamanho):
        for nome in candidatos:
            try:
                return ImageFont.truetype(nome, tamanho)
            except (IOError, OSError):
                pass
        return None  # fonte não disponível

    def letra_para_b64(letra, font):
        img = Image.new('L', (TAMANHO, TAMANHO), color=255)
        draw = ImageDraw.Draw(img)
        # centralizar
        bbox = draw.textbbox((0, 0), letra, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (TAMANHO - w) // 2 - bbox[0]
        y = (TAMANHO - h) // 2 - bbox[1]
        draw.text((x, y), letra, font=font, fill=0)
        buf = BytesIO()
        img.save(buf, format='PNG')
        return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()

    resultado = {}
    fontes_disponiveis = []

    for nome_fonte, candidatos in FONTES:
        font = carregar_fonte(candidatos, FONTE_PT)
        if font is None:
            continue  # pula fontes não instaladas
        fontes_disponiveis.append(nome_fonte)
        resultado[nome_fonte] = {}
        for letra in ALFABETO:
            resultado[nome_fonte][letra] = letra_para_b64(letra, font)

    # fallback: se nenhuma fonte foi encontrada, usa a padrão do Pillow
    if not fontes_disponiveis:
        font = ImageFont.load_default()
        fontes_disponiveis.append("Padrão")
        resultado["Padrão"] = {}
        for letra in ALFABETO:
            resultado["Padrão"][letra] = letra_para_b64(letra, font)

    return jsonify({
        'fontes':  fontes_disponiveis,
        'letras':  ALFABETO,
        'imagens': resultado,
    })


if __name__ == '__main__':
    app.run(debug=True)
