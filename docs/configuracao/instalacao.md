# Instalação e preparação do ambiente

Esta página descreve a preparação do ambiente Python e os passos iniciais para executar o projeto. A referência de versão utilizada na documentação é Python 3.12.

## Pré-requisitos

- Python 3.12;
- Git;
- conexão com a internet para obter dependências, dados e modelos;
- espaço livre em disco. O modo completo exige espaço adicional para corpus, índice lexical e caches de modelos;
- memória suficiente para carregar o índice e executar o modelo local.

O documento técnico registra Windows 11 como ambiente de teste principal. Linux e macOS podem funcionar, mas não são declarados como validados por aquele registro.

## Clonar o repositório

```bash
git clone https://github.com/pedr0o7/PAA_proj_disc_2_2026.git
cd PAA_proj_disc_2_2026
```

## Criar o ambiente virtual

### Windows (PowerShell)

```powershell
cd busca
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux

```bash
cd busca
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Obter o corpus

A partir da raiz do repositório, execute a coleta:

```bash
python dados/coletar_gutenberg.py --contato "seu-email@exemplo.com"
```

A coleta prepara o diretório `dados/gutenberg_10gb/`. Consulte também a página de coleta de dados para detalhes sobre origem, licença, extração e arquivos gerados.

## Primeira consulta

Com o ambiente ativo e o corpus disponível:

```bash
cd busca
python consultar.py -p "Who is Captain Ahab?"
```

Na primeira execução, o sistema pode selecionar as passagens, calcular embeddings e baixar os modelos necessários. Os caches são reutilizados em execuções posteriores.

## Autenticação e acesso ao Hugging Face

Alguns modelos ou datasets podem exigir autenticação conforme as condições de acesso do repositório. Configure o acesso pelo mecanismo oficial do Hugging Face quando necessário. Não inclua tokens pessoais no repositório nem em arquivos versionados.

## Observação sobre caminhos

Os comandos acima pressupõem execução a partir da raiz do projeto, exceto quando o bloco indica `cd busca`. Antes de executar um comando, confira o diretório atual para evitar caminhos relativos incorretos.
