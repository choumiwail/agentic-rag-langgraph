# Agent de recherche dans un CV

Le notebook et le serveur LangGraph utilisent les mêmes outils dans
`rag_agentic_app.py`. Le projet traite un seul CV à la fois.

## Démarrage sous PowerShell

Depuis la racine avec Python 3.14 et uv, exécutez `uv sync --locked`.
Si le fichier .env est absent, créez-le avec
`Copy-Item .env.example .env`. Renseignez OPENAI_API_KEY localement.
Les variables déjà définies dans le processus sont prioritaires.

Placez un seul PDF contenant du texte à la racine ou indiquez CV_PATH
(chemin absolu ou relatif au projet). Un scan nécessite un OCR préalable.
Ouvrez `rag_agentic.ipynb` avec le noyau .venv ou lancez
`uv run --locked langgraph dev`. Le graphe s'appelle `rag_agentic_ag`.
Depuis Python, appelez `rag_agentic_agent()` pour obtenir le graphe compilé.
La commande historique du paquet affiche uniquement un message d'accueil.

## Fonctionnement et confidentialité

- Le premier découpage peut télécharger le vocabulaire tiktoken. La cible
  est de 300 tokens avec un chevauchement de 20. Si le modèle est inconnu,
  o200k_base fournit une estimation.
- La première recherche envoie les extraits à OpenAI pour les embeddings.
  Le notebook déclenche cette étape explicitement après la prévisualisation.
  Les recherches envoient également la requête. Le modèle gpt-6-astra
  reçoit les messages et les résultats des outils. Ces appels peuvent être facturés.
- Utilisez uniquement des documents autorisés. Évitez les traces contenant
  des données personnelles et effacez les sorties du notebook avant tout commit.
  Git ignore les PDF, .env et les données locales de LangGraph.
- Chroma conserve les vecteurs en mémoire. Le cache dépend du chemin, de
  la date de modification et de la taille. Redémarrez le processus et ouvrez
  une nouvelle conversation lors d'un changement de candidat. Les anciennes
  collections peuvent rester en mémoire jusqu'à l'arrêt du processus.
- Les données d'entreprise sont des exemples fixes. Ne les utilisez pas
  pour prendre une décision. Les consignes du modèle ne garantissent pas
  une protection complète contre les instructions intégrées aux PDF.

## Vérification

```powershell
uv lock --check
uv pip check
uv run --locked python -m unittest discover -s tests -v
```

La suite utilise des embeddings déterministes et une clé factice.
Elle vérifie la configuration, les PDF invalides, la sélection du document,
le repli du tokenizer, Chroma, le cache et les outils.
