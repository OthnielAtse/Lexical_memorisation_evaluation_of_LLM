
# Lexical Memorisation Evaluation of LLM

Ce projet permet d’évaluer la mémorisation lexicale des modèles de langage (LLM) via différentes tâches :

* **Reverse Dictionary (D2W)**
* **Equations Analogiques lexicales**

Les modèles sont interrogés via une API.

---


## 1. Installation

### Prérequis

* **Python 3.10+**
* **Git**
* **Git Bash** *(pour lancer les scripts `.sh` sur Windows)*


---

## 2. Installation de l’environnement Python

Clonez le projet :

```bash
git clone https://scm.univ-tours.fr/22411618t/lexical_memorisation_evaluation_of_llm.git
cd lexical_memorisation_evaluation_of_llm
```

Créez un environnement virtuel :

```bash
python -m venv .venv
```

Activez-le :

### Sous Windows (PowerShell) :

```powershell
.\.venv\Scripts\activate
```

### Sous Git Bash / Linux / macOS :

```bash
source .venv/bin/activate
```

Installez les dépendances :

```bash
pip install -r requirements.txt
```

---

##  3. Exécution des scripts (Bash)

Sur **Windows**, ouvrez **Git Bash** ou le shell de vscode, sinon les scripts `.sh` ne fonctionneront pas.

Exécution pour générer les jeux de données:

```bash
./cmds_shell/corpus.sh
```
Exécution pour les experimentations (evaluation):

```bash
./cmds_shell/eval.sh
```


Si vous êtes dans PowerShell, utilisez :

```powershell
sh ./cmds_shell/eval.sh
```

---

## 6.importants

* Vérifier que le serveur Ollama / Llama est accessible via son `base_url`. Accessible en se connectant à vpn (celui de l'école) si vous travaillez à l'exterieur du reseau de l'université

---

## 7. Licence

Projet académique — Université de Tours — Master Data Science for Societal Challenges.

