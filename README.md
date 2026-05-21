# PneumoScan — Detector de Pneumonia por Raio-X

Interface web local para analisar raios-X e detectar pneumonia usando o modelo treinado no Google Colab.

## 📁 Estrutura de pastas

```
pneumonia-detector/
├── app.py                  ← Servidor Flask (back-end)
├── requirements.txt        ← Dependências Python
├── pneumonia_model.h5      ← ⬅ Coloque aqui o modelo do Colab
├── templates/
│   └── index.html          ← Interface principal
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── main.js
```

## 🚀 Como rodar

### 1. Instalar dependências
```bash
pip install -r requirements.txt
```

### 2. Adicionar o modelo treinado
Baixe o `pneumonia_model.h5` do Google Colab e coloque na **raiz** do projeto (mesma pasta do `app.py`).

> Sem o modelo, a aplicação roda em **modo demo** com resultados simulados — útil para testar a interface.

### 3. Iniciar o servidor
```bash
python app.py
```

### 4. Acessar no navegador
```
http://localhost:5000
```

## ⚙️ Como funciona

- O Flask serve a interface HTML
- Quando você envia uma imagem, ela vai para `/predict`
- O servidor carrega o modelo `.h5`, redimensiona a imagem para 224×224, normaliza (÷255) e passa pela CNN
- Score > 0.5 → Pneumonia | Score ≤ 0.5 → Normal
- O resultado e a confiança aparecem na tela

## 🧠 Modelo (do Colab)

O modelo é uma CNN simples treinada com dataset de raio-X de tórax:
- 3 camadas Conv2D (32 → 64 → 128 filtros)
- MaxPooling após cada Conv
- Dense(128) + Dense(1, sigmoid)
- Classificação binária: PNEUMONIA vs NORMAL
