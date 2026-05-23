import numpy as np

class Adaline:
    def __init__(self, taxa_aprendizado=0.0005, epocas=150):
        self.alpha = taxa_aprendizado
        self.epocas = epocas
        self.w = None
        self.b = None
        self.erros = []

    def treinar(self, X, t):
        n_amostras, n_caracteristicas = X.shape
        self.w = np.random.uniform(-0.01, 0.01, n_caracteristicas)
        self.b = np.random.uniform(-0.01, 0.01)
        self.erros = []

        for _ in range(self.epocas):
            erro_quadratico = 0
            for xi, ti in zip(X, t):
                u = np.dot(xi, self.w) + self.b
                erro = ti - u
                self.w += self.alpha * erro * xi
                self.b += self.alpha * erro
                erro_quadratico += erro ** 2
            self.erros.append(0.5 * erro_quadratico)

    def prever(self, X):
        saida_linear = np.dot(X, self.w) + self.b
        return np.where(saida_linear >= 0.0, 1, -1)

    def passo_a_passo(self, xi, d):
        u = float(np.dot(xi, self.w) + self.b)
        erro = d - u
        E = 0.5 * (erro ** 2)
        w_novo = self.w + self.alpha * erro * xi
        b_novo = float(self.b + self.alpha * erro)
        return {
            "u": round(u, 6),
            "E": round(E, 6),
            "d": round(float(d), 6),
            "erro": round(float(erro), 6),
            "eta": self.alpha,
            "w_antes":  [round(float(v), 6) for v in self.w[:5]],
            "w_depois": [round(float(v), 6) for v in w_novo[:5]],
            "b_antes":  round(float(self.b), 6),
            "b_depois": round(b_novo, 6),
        }
