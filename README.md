# Agentic RAG avec LangGraph

Cet agent répond en français à des questions sur un CV au format PDF.
Il peut rechercher des passages du document et appeler un second outil qui
renvoie des **données d’entreprise fictives**. Le projet traite un seul CV à la fois.

## Démarrage rapide

Prévoyez Python 3.14, uv, un PDF contenant du texte et une clé OpenAI
ayant accès aux embeddings et au modèle `gpt-6-astra`.
Pour le notebook, utilisez un éditeur compatible Jupyter avec le noyau de
l’environnement `.venv`.

Depuis la racine du dépôt, dans PowerShell, exécutez les commandes suivantes.

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Renseignez le fichier `.env` puis placez un PDF à la racine ou indiquez son chemin.

| Variable | Utilisation |
| --- | --- |
| `OPENAI_API_KEY` | Clé requise à la configuration de l’agent. |
| `CV_PATH` | Chemin absolu ou relatif à la racine du dépôt. Si la valeur est vide, la racine doit contenir exactement un PDF. |
| `LANGSMITH_TRACING` | Le modèle de configuration propose `false` pour désactiver le traçage LangSmith. |

Le chargement par `configure()` préserve les variables existantes du processus.
Redémarrez le noyau ou le serveur après avoir modifié le fichier `.env`.

## Interroger le CV

### Notebook

Ouvrez [rag_agentic.ipynb](rag_agentic.ipynb) et exécutez les cellules dans l’ordre.
La première étape affiche le nombre d’extraits. Le premier usage de tiktoken
peut télécharger le vocabulaire. La cellule d’indexation envoie ensuite les
extraits à OpenAI. Modifiez la variable `question` pour tester une autre demande.

### Serveur de développement LangGraph

Sous Windows, activez UTF-8 dans la session pour éviter les erreurs
d’affichage de la console lors de la redirection des sorties.

```powershell
$env:PYTHONUTF8 = "1"
uv run --locked langgraph dev
```

Sélectionnez le graphe `rag_agentic_ag` déclaré dans [langgraph.json](langgraph.json).
Le serveur construit l’agent via `rag_agentic_agent()`. La première recherche
déclenche l’indexation si elle n’a pas déjà eu lieu dans ce processus.

### Exemple Python

Dans un interpréteur lancé avec `uv run --locked python` à la racine du dépôt, exécutez cet exemple.

```python
from rag_agentic_app import rag_agentic_agent

agent = rag_agentic_agent()
result = agent.invoke({
    "messages": [("user", "Quels diplômes le CV mentionne-t-il ?")]
})
print(result["messages"][-1].text)
```

## Architecture et fonctionnement

| Fichier | Responsabilité |
| --- | --- |
| [rag_agentic_app.py](rag_agentic_app.py) | Configuration, extraction, recherche, outils et création du graphe. |
| [rag_agentic.ipynb](rag_agentic.ipynb) | Démonstration interactive utilisant le module partagé. |
| [langgraph.json](langgraph.json) | Déclaration du graphe et du fichier d’environnement. |
| [src/agentic_rag_langgraph](src/agentic_rag_langgraph) | Point d’entrée du paquet. La commande `agentic-rag-langgraph` affiche uniquement un message d’accueil. |
| [pyproject.toml](pyproject.toml) et [uv.lock](uv.lock) | Métadonnées, dépendances et versions verrouillées. |
| [tests/test_rag.py](tests/test_rag.py) | Tests unitaires et d’intégration locaux. |

1. **Extraction.** pypdf lit les pages et conserve leur numéro à partir de zéro.
   Les pages sans texte sont ignorées. Un scan sans texte nécessite un OCR préalable.
2. **Découpage.** LangChain vise 300 tokens par extrait avec un chevauchement de
   20 tokens. Si tiktoken ne reconnaît pas le modèle, `o200k_base` fournit une estimation.
3. **Indexation.** OpenAIEmbeddings calcule les vecteurs. Chroma les conserve
   dans une collection en mémoire propre à chaque index.
4. **Recherche.** LangChain et LangGraph permettent au modèle de choisir les outils.
   `retriever_tool` renvoie jusqu’à dix passages. `get_company_infos` renvoie
   toujours le même secteur et le même chiffre d’affaires de démonstration.

Le découpage et l’index sont réutilisés dans le processus tant que le chemin,
la taille et la date de modification du PDF restent identiques. Une modification
qui conserve ces trois valeurs nécessite un redémarrage.

## Confidentialité et limites

- Utilisez un document autorisé. Les requêtes, les extraits et les résultats
  des outils peuvent être transmis à OpenAI. Les appels peuvent être facturés.
- Git ignore les PDF et `.env`. Effacez les sorties du notebook avant tout commit.
- Pour changer de candidat, redémarrez le processus et ouvrez une nouvelle
  conversation. Les anciennes collections peuvent rester en mémoire jusqu’à l’arrêt.
- Vérifiez les réponses dans le PDF. Les consignes de l’agent ne garantissent
  pas qu’il ignorera toutes les instructions présentes dans le document.

## Tests et vérifications

```powershell
uv lock --check
uv pip check
uv run --locked python -m unittest discover -s tests -v
```

Les tests utilisent des fichiers temporaires, des embeddings déterministes
et des réponses de modèle simulées. Ils couvrent la configuration, les PDF
invalides, le choix du fichier, le repli du tokenizer, le cache, l’isolation
des collections Chroma et le passage par l’outil de recherche dans le graphe.
Ils ne nécessitent ni clé réelle ni CV personnel.
