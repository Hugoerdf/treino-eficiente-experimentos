"""Verified Curriculum Factory — prototipo (2026-12-20, nao publicado).

Sintese de exemplos de codigo VERIFICAVEIS: cada exemplo nasce com
especificacao, implementacao e testes cujos valores esperados vem de
um ORACULO independente (forca bruta / definicao matematica), nunca da
propria implementacao gerada. Validador separado: parse AST (sem
imports, sem I/O), compila, executa em namespace isolado e corre os
testes; teste de mutacao prova que os testes tem dentes (solucao
mutada tem de falhar). Dedup exato (hash), estrutural (AST normalizada)
e quase-duplicado (Jaccard de 5-gramas de tokens).

Holdout: o corpus real de validacao/teste NUNCA entra na geracao —
nem texto, nem estatisticas, nem templates derivados dele. As familias
sao escritas a mao a partir de conceitos, nao extraidas do holdout.
"""
import ast, hashlib, json, math, random, re, time
from collections import Counter

# ---------------------------------------------------------------- familias
# Cada familia: nivel, gerador(rng)->(codigo, nome_funcao, testes)
# testes = [(args_tuple, esperado)] com esperado do oraculo independente.

def _soma_multiplos(rng):
    k = rng.choice([2, 3, 4, 5, 6, 7])
    cod = (f"def soma_multiplos(n):\n"
           f"    \"\"\"Soma os multiplos de {k} de 1 ate n, inclusive.\"\"\"\n"
           f"    total = 0\n"
           f"    for i in range(1, n + 1):\n"
           f"        if i % {k} == 0:\n"
           f"            total += i\n"
           f"    return total\n")
    testes = [((n,), sum(i for i in range(1, n + 1) if i % k == 0))
              for n in (0, 1, k, 10, 37, 100)]
    return cod, "soma_multiplos", testes

def _conta_maiores(rng):
    lim = rng.choice([0, 5, 10, -3, 50])
    cod = (f"def conta_maiores(xs):\n"
           f"    \"\"\"Conta quantos elementos sao maiores que {lim}.\"\"\"\n"
           f"    c = 0\n"
           f"    for x in xs:\n"
           f"        if x > {lim}:\n"
           f"            c += 1\n"
           f"    return c\n")
    casos = [[], [lim], [lim + 1, lim - 1, lim + 5], list(range(-5, 60, 7))]
    return cod, "conta_maiores", [((c,), sum(1 for x in c if x > lim)) for c in casos]

def _filtra(rng):
    par = rng.random() < 0.5
    nome = "filtra_pares" if par else "filtra_impares"
    cond = "x % 2 == 0" if par else "x % 2 == 1"
    cod = (f"def {nome}(xs):\n"
           f"    \"\"\"Devolve os elementos {'pares' if par else 'impares'}, ordem preservada.\"\"\"\n"
           f"    return [x for x in xs if {cond}]\n")
    casos = [[], [1, 2, 3, 4], list(range(20)), [-3, -2, -1, 0]]
    oraculo = (lambda c: [x for x in c if x % 2 == 0]) if par else \
              (lambda c: [x for x in c if x % 2 == 1])
    return cod, nome, [((c,), oraculo(c)) for c in casos]

def _soma_digitos(rng):
    base = rng.choice([10, 10, 8, 16])
    cod = (f"def soma_digitos(n):\n"
           f"    \"\"\"Soma dos digitos de n em base {base}; n >= 0.\"\"\"\n"
           f"    total = 0\n"
           f"    while n > 0:\n"
           f"        total += n % {base}\n"
           f"        n //= {base}\n"
           f"    return total\n")
    def oraculo(n):
        s = 0
        while n:
            s += n % base; n //= base
        return s
    return cod, "soma_digitos", [((n,), oraculo(n)) for n in (0, 5, 123, 98765)]

def _fib(rng):
    cod = ("def fib(n):\n"
           "    \"\"\"n-esimo numero de Fibonacci, fib(0)=0, fib(1)=1.\"\"\"\n"
           "    a, b = 0, 1\n"
           "    for _ in range(n):\n"
           "        a, b = b, a + b\n"
           "    return a\n")
    def oraculo(n):  # forma fechada de Binet, independente da iteracao
        phi = (1 + math.sqrt(5)) / 2
        return round(phi ** n / math.sqrt(5))
    return cod, "fib", [((n,), oraculo(n)) for n in (0, 1, 2, 10, 20, 30)]

def _mdc(rng):
    cod = ("def mdc(a, b):\n"
           "    \"\"\"Maximo divisor comum de a e b nao negativos.\"\"\"\n"
           "    while b:\n"
           "        a, b = b, a % b\n"
           "    return a\n")
    return cod, "mdc", [((a, b), math.gcd(a, b))
                         for a, b in [(0, 5), (12, 18), (7, 13), (270, 192)]]

def _primo(rng):
    cod = ("def eh_primo(n):\n"
           "    \"\"\"True se n for primo.\"\"\"\n"
           "    if n < 2:\n"
           "        return False\n"
           "    d = 2\n"
           "    while d * d <= n:\n"
           "        if n % d == 0:\n"
           "            return False\n"
           "        d += 1\n"
           "    return True\n")
    def oraculo(n):
        return n >= 2 and all(n % d for d in range(2, n))
    return cod, "eh_primo", [((n,), oraculo(n)) for n in (0, 1, 2, 3, 4, 17, 91, 97)]

def _frequencia(rng):
    cod = ("def frequencia(xs):\n"
           "    \"\"\"Mapa elemento -> numero de ocorrencias.\"\"\"\n"
           "    cont = {}\n"
           "    for x in xs:\n"
           "        cont[x] = cont.get(x, 0) + 1\n"
           "    return cont\n")
    casos = [[], [1], [1, 2, 1, 3, 2, 1], list("banana")]
    return cod, "frequencia", [((c,), dict(Counter(c))) for c in casos]

def _palindromo(rng):
    cod = ("def eh_palindromo(s):\n"
           "    \"\"\"True se s se ler igual nos dois sentidos.\"\"\"\n"
           "    i, j = 0, len(s) - 1\n"
           "    while i < j:\n"
           "        if s[i] != s[j]:\n"
           "            return False\n"
           "        i += 1\n"
           "        j -= 1\n"
           "    return True\n")
    casos = ["", "a", "aba", "abc", "racecar", "python"]
    return cod, "eh_palindromo", [((c,), c == c[::-1]) for c in casos]

def _ordena_por(rng):
    cod = ("def ordena_por_tamanho(palavras):\n"
           "    \"\"\"Ordena por (tamanho, palavra).\"\"\"\n"
           "    return sorted(palavras, key=lambda p: (len(p), p))\n")
    casos = [[], ["bb", "a", "cc"], ["banana", "uva", "kiwi", "a"]]
    return cod, "ordena_por_tamanho", \
        [((c,), sorted(c, key=lambda p: (len(p), p))) for c in casos]

def _max_sublista(rng):
    cod = ("def maior_soma_contigua(xs):\n"
           "    \"\"\"Maior soma de sublista contigua nao vazia (Kadane).\"\"\"\n"
           "    melhor = atual = xs[0]\n"
           "    for x in xs[1:]:\n"
           "        atual = max(x, atual + x)\n"
           "        melhor = max(melhor, atual)\n"
           "    return melhor\n")
    def oraculo(xs):  # forca bruta O(n^2), independente de Kadane
        return max(sum(xs[i:j]) for i in range(len(xs))
                   for j in range(i + 1, len(xs) + 1))
    casos = [[1], [-2, 1, -3, 4, -1, 2, 1, -5, 4], [-5, -1, -3], [5, 4, -1, 7, 8]]
    return cod, "maior_soma_contigua", [((c,), oraculo(c)) for c in casos]

def _composicao(rng):
    k = rng.choice([2, 3, 5])
    cod = (f"def soma_quadrados_multiplos(xs):\n"
           f"    \"\"\"Soma dos quadrados dos multiplos de {k}.\"\"\"\n"
           f"    total = 0\n"
           f"    for x in xs:\n"
           f"        if x % {k} == 0:\n"
           f"            total += x * x\n"
           f"    return total\n")
    casos = [[], [k, 2 * k, 1], list(range(1, 30))]
    return cod, "soma_quadrados_multiplos", \
        [((c,), sum(x * x for x in c if x % k == 0)) for c in casos]

def _classe_contador(rng):
    passo = rng.choice([1, 2, 5])
    cod = (f"class Contador:\n"
           f"    \"\"\"Contador que avanca de {passo} em {passo}.\"\"\"\n"
           f"    def __init__(self):\n"
           f"        self.valor = 0\n"
           f"    def avanca(self):\n"
           f"        self.valor += {passo}\n"
           f"        return self.valor\n"
           f"\n"
           f"def avanca_n(n):\n"
           f"    c = Contador()\n"
           f"    for _ in range(n):\n"
           f"        c.avanca()\n"
           f"    return c.valor\n")
    return cod, "avanca_n", [((n,), n * passo) for n in (0, 1, 7, 100)]

def _busca_binaria(rng):
    cod = ("def busca_binaria(xs, alvo):\n"
           "    \"\"\"Indice de alvo em xs ordenada, ou -1.\"\"\"\n"
           "    lo, hi = 0, len(xs) - 1\n"
           "    while lo <= hi:\n"
           "        meio = (lo + hi) // 2\n"
           "        if xs[meio] == alvo:\n"
           "            return meio\n"
           "        if xs[meio] < alvo:\n"
           "            lo = meio + 1\n"
           "        else:\n"
           "            hi = meio - 1\n"
           "    return -1\n")
    import bisect
    casos = [([], 1), ([1, 3, 5], 3), ([1, 3, 5], 4), (list(range(0, 100, 3)), 42)]
    def oraculo(xs, alvo):
        i = bisect.bisect_left(xs, alvo)
        return i if i < len(xs) and xs[i] == alvo else -1
    return cod, "busca_binaria", [((xs, a), oraculo(xs, a)) for xs, a in casos]

def _pipeline_lista(rng):
    """Composicional: filtro -> mapa -> reducao. Oraculo avalia a
    especificacao directamente, sem passar pelo codigo gerado."""
    k = rng.choice([2, 3, 4, 5, 7])
    lim = rng.choice([-5, 0, 3, 10])
    filtro = rng.choice(["mod", "maior", "par", "positivo"])
    mapa = rng.choice(["quadrado", "vezes", "mais", "abs", "identidade"])
    c = rng.choice([2, 3, -1, 5])
    reducao = rng.choice(["soma", "conta", "maximo", "lista"])
    estilo = rng.choice(["loop", "comp"])
    v = rng.choice(["x", "v", "item", "n"])
    cond = {"mod": f"{v} % {k} == 0", "maior": f"{v} > {lim}",
            "par": f"{v} % 2 == 0", "positivo": f"{v} > 0"}[filtro]
    expr = {"quadrado": f"{v} * {v}", "vezes": f"{v} * {c}",
            "mais": f"{v} + {c}", "abs": f"abs({v})",
            "identidade": v}[mapa]
    nome = "processa_lista"
    spec = f"Aplica filtro {filtro}, mapa {mapa} e reducao {reducao}."
    if estilo == "comp":
        corpo = f"    vals = [{expr} for {v} in xs if {cond}]\n"
    else:
        corpo = (f"    vals = []\n    for {v} in xs:\n"
                 f"        if {cond}:\n            vals.append({expr})\n")
    fim = {"soma": "    return sum(vals)\n",
           "conta": "    return len(vals)\n",
           "maximo": "    return max(vals) if vals else 0\n",
           "lista": "    return vals\n"}[reducao]
    cod = f"def {nome}(xs):\n    \"\"\"{spec}\"\"\"\n{corpo}{fim}"
    def oraculo(xs):
        def passa(x):
            return {"mod": x % k == 0, "maior": x > lim,
                    "par": x % 2 == 0, "positivo": x > 0}[filtro]
        def aplica(x):
            return {"quadrado": x * x, "vezes": x * c, "mais": x + c,
                    "abs": abs(x), "identidade": x}[mapa]
        vals = [aplica(x) for x in xs if passa(x)]
        return {"soma": sum(vals), "conta": len(vals),
                "maximo": max(vals) if vals else 0, "lista": vals}[reducao]
    casos = [[], [1, 2, 3], list(range(-5, 25)), [k, 2 * k, -k, lim + 1]]
    return cod, nome, [((caso,), oraculo(caso)) for caso in casos]

def _expressao(rng):
    """Arvore de expressao aritmetica aleatoria; oraculo avalia a arvore."""
    def arvore(prof):
        if prof == 0 or rng.random() < 0.35:
            return rng.choice([("x",), ("const", rng.choice([2, 3, 5, -1, 7]))])
        op = rng.choice(["+", "-", "*"])
        return (op, arvore(prof - 1), arvore(prof - 1))
    def texto(t):
        if t[0] == "x":
            return "x"
        if t[0] == "const":
            return f"({t[1]})" if t[1] < 0 else str(t[1])
        return f"({texto(t[1])} {t[0]} {texto(t[2])})"
    def avalia(t, x):
        if t[0] == "x":
            return x
        if t[0] == "const":
            return t[1]
        a, b = avalia(t[1], x), avalia(t[2], x)
        return a + b if t[0] == "+" else a - b if t[0] == "-" else a * b
    t = arvore(rng.choice([2, 3, 3, 4]))
    cod = (f"def calcula(x):\n"
           f"    \"\"\"Devolve {texto(t)}.\"\"\"\n"
           f"    return {texto(t)}\n")
    return cod, "calcula", [((x,), avalia(t, x)) for x in (0, 1, -2, 5, 10)]

def _texto(rng):
    op = rng.choice(["vogais", "inverte_palavras", "maiusculas_conta",
                     "sem_espacos", "primeiras_letras"])
    if op == "vogais":
        cod = ("def conta_vogais(s):\n"
               "    \"\"\"Conta vogais minusculas e maiusculas.\"\"\"\n"
               "    c = 0\n"
               "    for ch in s:\n"
               "        if ch in 'aeiouAEIOU':\n"
               "            c += 1\n"
               "    return c\n")
        casos = ["", "banana", "Python", "AEIOU xyz"]
        return cod, "conta_vogais", \
            [((c,), sum(1 for ch in c if ch in "aeiouAEIOU")) for c in casos]
    if op == "inverte_palavras":
        cod = ("def inverte_palavras(s):\n"
               "    \"\"\"Inverte a ordem das palavras.\"\"\"\n"
               "    return ' '.join(s.split()[::-1])\n")
        casos = ["", "ola mundo", "um dois tres"]
        return cod, "inverte_palavras", \
            [((c,), " ".join(c.split()[::-1])) for c in casos]
    if op == "sem_espacos":
        cod = ("def sem_espacos(s):\n"
               "    \"\"\"Remove todos os espacos.\"\"\"\n"
               "    return ''.join(ch for ch in s if ch != ' ')\n")
        casos = ["", "a b c", " sem espacos "]
        return cod, "sem_espacos", \
            [((c,), "".join(ch for ch in c if ch != " ")) for c in casos]
    if op == "primeiras_letras":
        cod = ("def primeiras_letras(s):\n"
               "    \"\"\"Primeira letra de cada palavra, juntas.\"\"\"\n"
               "    return ''.join(p[0] for p in s.split())\n")
        casos = ["", "ola mundo", "verified curriculum factory"]
        return cod, "primeiras_letras", \
            [((c,), "".join(p[0] for p in c.split())) for c in casos]
    cod = ("def conta_maiusculas(s):\n"
           "    \"\"\"Conta letras maiusculas A-Z.\"\"\"\n"
           "    c = 0\n"
           "    for ch in s:\n"
           "        if 'A' <= ch <= 'Z':\n"
           "            c += 1\n"
           "    return c\n")
    casos = ["", "AbC", "python", "XYZ abc"]
    return cod, "conta_maiusculas", \
        [((c,), sum(1 for ch in c if "A" <= ch <= "Z")) for c in casos]


def _soma_intervalo(rng):
    passo = rng.choice([1, 2, 3, 5])
    cod = (f"def soma_intervalo(a, b):\n"
           f"    \"\"\"Soma de a ate b de {passo} em {passo}.\"\"\"\n"
           f"    total = 0\n"
           f"    i = a\n"
           f"    while i <= b:\n"
           f"        total += i\n"
           f"        i += {passo}\n"
           f"    return total\n")
    casos = [(0, 10), (1, 100), (5, 5), (10, 0)]
    return cod, "soma_intervalo", [((a, b), sum(range(a, b + 1, passo))) for a, b in casos]

def _conta_primos(rng):
    cod = ("def conta_primos(n):\n"
           "    \"\"\"Quantos primos ha de 2 ate n.\"\"\"\n"
           "    c = 0\n"
           "    for m in range(2, n + 1):\n"
           "        primo = True\n"
           "        d = 2\n"
           "        while d * d <= m:\n"
           "            if m % d == 0:\n"
           "                primo = False\n"
           "            d += 1\n"
           "        if primo:\n"
           "            c += 1\n"
           "    return c\n")
    def oraculo(n):
        return sum(1 for m in range(2, n + 1) if all(m % d for d in range(2, m)))
    return cod, "conta_primos", [((n,), oraculo(n)) for n in (0, 2, 10, 50, 100)]

def _rotacao(rng):
    k = rng.choice([1, 2, 3])
    cod = (f"def roda_esquerda(xs):\n"
           f"    \"\"\"Roda a lista {k} posicoes para a esquerda.\"\"\"\n"
           f"    if not xs:\n"
           f"        return []\n"
           f"    r = {k} % len(xs)\n"
           f"    return xs[r:] + xs[:r]\n")
    casos = [[], [1], [1, 2, 3, 4], list(range(10))]
    def oraculo(xs):
        return xs[k % len(xs):] + xs[:k % len(xs)] if xs else []
    return cod, "roda_esquerda", [((c,), oraculo(c)) for c in casos]

def _anagrama(rng):
    cod = ("def sao_anagramas(a, b):\n"
           "    \"\"\"True se a e b tiverem as mesmas letras.\"\"\"\n"
           "    return sorted(a) == sorted(b)\n")
    casos = [("", ""), ("amor", "roma"), ("abc", "abd"), ("banana", "ananab")]
    return cod, "sao_anagramas", [((a, b), sorted(a) == sorted(b)) for a, b in casos]

# nivel: 1 laco simples, 2 condicional/string, 3 dict/ordenacao,
# 4 algoritmo classico, 5 composicao/classe
FAMILIAS = [
    (1, "soma_multiplos", _soma_multiplos),
    (1, "conta_maiores", _conta_maiores),
    (1, "soma_digitos", _soma_digitos),
    (2, "filtra", _filtra),
    (2, "palindromo", _palindromo),
    (2, "fib", _fib),
    (3, "frequencia", _frequencia),
    (3, "ordena", _ordena_por),
    (3, "mdc", _mdc),
    (4, "primo", _primo),
    (4, "busca_binaria", _busca_binaria),
    (4, "max_sublista", _max_sublista),
    (5, "composicao", _composicao),
    (5, "classe_contador", _classe_contador),
    (3, "pipeline_lista", _pipeline_lista),
    (3, "pipeline_lista", _pipeline_lista),
    (2, "expressao", _expressao),
    (2, "texto", _texto),
    (1, "soma_intervalo", _soma_intervalo),
    (4, "conta_primos", _conta_primos),
    (3, "rotacao", _rotacao),
    (2, "anagrama", _anagrama),
]

# ---------------------------------------------------------------- validador
PROIBIDOS = (ast.Import, ast.ImportFrom, ast.With, ast.Try, ast.Global)

def validar(codigo, nome_funcao, testes):
    """Validador independente: AST segura, compila, executa isolado."""
    try:
        arvore = ast.parse(codigo)
    except SyntaxError as e:
        return False, f"sintaxe: {e}"
    for no in ast.walk(arvore):
        if isinstance(no, PROIBIDOS):
            return False, f"no proibido: {type(no).__name__}"
        if isinstance(no, ast.Name) and no.id in ("open", "eval", "exec",
                                                  "__import__", "input"):
            return False, f"nome proibido: {no.id}"
    ns = {"__name__": "exemplo", "__builtins__": {"range": range, "len": len, "sum": sum,
                           "min": min, "max": max, "sorted": sorted,
                           "abs": abs, "enumerate": enumerate, "zip": zip,
                           "__build_class__": __build_class__, "object": object,
                           "True": True, "False": False, "None": None}}
    try:
        exec(compile(arvore, "<exemplo>", "exec"), ns)
        fn = ns[nome_funcao]
        for args, esperado in testes:
            obtido = fn(*[list(a) if isinstance(a, list) else a for a in args])
            if obtido != esperado:
                return False, f"teste {args}: {obtido!r} != {esperado!r}"
    except Exception as e:
        return False, f"execucao: {type(e).__name__}: {e}"
    return True, "ok"

def mutar(codigo):
    """Mutacao simples para provar dentes dos testes."""
    for a, b in [(" += ", " -= "), (" == ", " != "), (" < ", " > "),
                 ("return total", "return total + 1"),
                 ("return c", "return c + 1")]:
        if a in codigo:
            return codigo.replace(a, b, 1)
    return codigo.replace("return", "return 1 + (", 1) + ")"

# ---------------------------------------------------------------- dedup
def hash_exato(codigo):
    return hashlib.sha256(codigo.encode()).hexdigest()

def hash_estrutural(codigo):
    """AST normalizada: nomes de funcao/argumentos apagados, constantes
    mantidas — apanha copias com rename."""
    arvore = ast.parse(codigo)
    nomes = {}
    for no in ast.walk(arvore):
        if isinstance(no, (ast.FunctionDef, ast.ClassDef)):
            no.name = "F"
        if isinstance(no, ast.arg):
            no.arg = "a"
        if isinstance(no, ast.Name):
            nomes.setdefault(no.id, f"v{len(nomes)}")
            no.id = nomes[no.id]
    return hashlib.sha256(ast.dump(arvore).encode()).hexdigest()

def ngramas(codigo, n=5):
    toks = re.findall(r"[A-Za-z_]+|\d+|[^\sA-Za-z0-9_]", codigo)
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}

def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0

# ---------------------------------------------------------------- fabrica
def gerar(n_pedidos, seed=20261220, limiar_jaccard=0.92):
    rng = random.Random(seed)
    aceites, vistos_exato, vistos_estr, gramas = [], set(), set(), []
    stats = Counter()
    t0 = time.perf_counter()
    tentativas = 0
    while len(aceites) < n_pedidos and tentativas < n_pedidos * 50:
        tentativas += 1
        nivel, familia, gen = FAMILIAS[rng.randrange(len(FAMILIAS))]
        codigo, nome, testes = gen(rng)
        he, hs = hash_exato(codigo), hash_estrutural(codigo)
        if he in vistos_exato:
            stats["dup_exato"] += 1; continue
        if hs in vistos_estr:
            stats["dup_estrutural"] += 1; continue
        g = ngramas(codigo)
        if any(jaccard(g, outro) > limiar_jaccard for fam, outro in gramas[-300:] if fam == familia):
            stats["quase_dup"] += 1; continue
        ok, motivo = validar(codigo, nome, testes)
        if not ok:
            stats["rejeitado_validacao"] += 1; continue
        ok_mut, _ = validar(mutar(codigo), nome, testes)
        if ok_mut:
            stats["testes_sem_dentes"] += 1; continue
        vistos_exato.add(he); vistos_estr.add(hs); gramas.append((familia, g))
        aceites.append({"nivel": nivel, "familia": familia, "codigo": codigo,
                        "funcao": nome, "n_testes": len(testes),
                        "bytes": len(codigo.encode()), "sha256": he})
        stats["aceite"] += 1
    dt = time.perf_counter() - t0
    return aceites, {"tentativas": tentativas, "tempo_s": round(dt, 3),
                     "exemplos_por_s": round(len(aceites) / dt, 1) if dt else None,
                     **dict(stats)}

if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    exemplos, stats = gerar(n)
    por_nivel = Counter(e["nivel"] for e in exemplos)
    por_familia = Counter(e["familia"] for e in exemplos)
    total_bytes = sum(e["bytes"] for e in exemplos)
    print(json.dumps({"pedidos": n, "aceites": len(exemplos),
                      "bytes_total": total_bytes,
                      "bytes_medio": round(total_bytes / max(1, len(exemplos)), 1),
                      "por_nivel": dict(sorted(por_nivel.items())),
                      "por_familia": dict(por_familia), **stats}, indent=2))
