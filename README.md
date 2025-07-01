# Dr.-Skinner
Learn and test project for skin scanning AI

## Installation
Für das Dependency Management und die Verwaltung der virtuellen Umgebung verwenden wir uv. 
UV kann über folgende Befehle installiert werden. 

**MacOS und Linux**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows**
```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
### Virtuelle Umgebung einrichten und verwenden 

Die Erstellung der virtuellen Umgebung erfolgt über den Befehl

```bash
uv sync
```
Dieser Befehl muss zu Beginn und nachdem weitere Dependencies hinzugefügt wurden ausgeführt werden. 
Wir syncen damit unsere virtuelle Umgebung mit den in `pyproject.toml` beschriebenen Dependencies. 
Die erstellte virtuelle Umgebung befindet sich in eurem Projektordner unter `.venv` und wird NICHT mit commitet (In GitHub hinzugefügt).

Die virutelle Umgebung kann über folgenden Befehl im Terminal aktiviert werden. Die virtuelle Umgebung steht dann NUR im Terminal zur Verfügung. 

**MacOS und Linux**

```bash
source .venv/bin/activate
```

**Windows**
```bash
.\venv\Scripts\activate
```

Für die Verwendung der virutellen Umgebung in VSCode wird sich VSCode sehr wahrscheinlich melden und anbieten die neue virtuelle Umgebung als Interpreter hinzufügen. 
Ansonste ist das Vorgehen unter folgendem [Link](https://code.visualstudio.com/docs/python/environments) beschrieben. 
