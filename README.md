# ⚡ SwingBot Web

App de swing trading con IA para mercado americano.

## Deploy en Railway (gratis)

### 1. Sube el código a GitHub
1. Crea cuenta en github.com
2. Crea repositorio nuevo llamado `swingbot-web`
3. Sube estos archivos: `app.py`, `requirements.txt`, `Procfile`, carpeta `templates/`

### 2. Deploy en Railway
1. Ve a railway.app y crea cuenta (gratis)
2. Click "New Project" → "Deploy from GitHub repo"
3. Selecciona tu repo `swingbot-web`
4. Railway detecta automáticamente el Procfile y hace deploy

### 3. Configura variables de entorno en Railway
En Railway → tu proyecto → Settings → Variables:
```
ANTHROPIC_API_KEY = sk-ant-tu-key-aqui
CAPITAL_USD = 5000
```

### 4. ¡Listo!
Railway te da una URL pública tipo:
`https://swingbot-web-production.up.railway.app`

Ábrela desde cualquier dispositivo — PC, tablet, celular.

## Desarrollo local
```bash
pip install -r requirements.txt
ANTHROPIC_API_KEY=tu-key python app.py
# Abre: http://localhost:5000
```
