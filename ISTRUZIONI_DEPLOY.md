# Come testare in locale e mettere online l'app

## 1. Testarla sul tuo PC (prima di tutto)

Apri il terminale **cmd** (non la console `>>>` di Python) dentro la cartella
di questo progetto, e lancia:

```
pip install -r requirements.txt
```

Assicurati di avere già un file `.env` in questa cartella (come per gli
altri script), con dentro:

```
LLM_API_KEY=sk-or-v1-la-tua-chiave
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL_NAME=nome/del-modello-chat-non-router
```

Poi avvia l'app con:

```
streamlit run app.py
```

Si aprirà da solo il browser su `http://localhost:8501`. La prima volta che
premi "Avvia simulazione" verrà scaricato il modello di embeddings (~470 MB):
è normale che ci metta un po', succede solo la prima volta.

## 2. Caricare il progetto su GitHub

1. Crea un repository nuovo su github.com (va bene anche privato).
2. Carica in quel repository: `app.py`, `requirements.txt`, `.gitignore`.
3. **NON caricare mai** il file `.env`: il `.gitignore` che ti ho preparato
   lo esclude già in automatico, ma controlla comunque prima di confermare
   il caricamento.

## 3. Deploy su Streamlit Community Cloud (gratis)

1. Vai su **share.streamlit.io** e accedi con l'account GitHub.
2. Clicca "New app", scegli il repository e il file `app.py`.
3. Prima di avviare il deploy, apri la sezione **"Advanced settings" → "Secrets"**
   e incolla (con le TUE chiavi vere):

   ```
   LLM_API_KEY = "sk-or-v1-la-tua-chiave"
   LLM_BASE_URL = "https://openrouter.ai/api/v1"
   LLM_MODEL_NAME = "nome/del-modello-chat-non-router"
   ```

4. Clicca "Deploy". Dopo qualche minuto avrai un link pubblico tipo
   `https://tuonome-app.streamlit.app` da mandare al professore.

## Cose a cui fare attenzione

- **Modelli gratuiti (`:free`) hanno rate limit bassi.** Se il professore
  o altri cliccano "Avvia simulazione" più volte di fila, potreste
  esaurire il limite orario/giornaliero: capita, non è un bug del tuo codice.
- **Non usare `openrouter/free`** come router automatico: seleziona a volte
  un modello di moderazione invece che un vero modello di chat, e l'output
  diventa strano (es. "User Safety: safe"). Scegli un modello specifico da
  openrouter.ai/models.
- **La memoria e il feed si resettano** ogni volta che qualcuno riapre
  l'app in una nuova sessione (nessun database persistente: è voluto, per
  restare semplice per la demo). Se in futuro vuoi che la simulazione
  "sopravviva" tra una visita e l'altra, è lì che si inserirebbe di nuovo
  SQLite — ma per proporla al professore non serve.
