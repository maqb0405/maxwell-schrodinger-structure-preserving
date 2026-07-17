import numpy as np


def generate_gauss_formula(vertice_left, vertice_right, gauss_type) -> tuple:
    """Generate points and weights of a Gauss rule on ``[x_l, x_r]``.

    A rule with ``k`` points is exact for polynomials of degree at most
    ``2*k - 1``.
    """
    h = vertice_right - vertice_left
    ctr = (vertice_right + vertice_left) / 2

    if gauss_type == 1:
        gauss_weight_normal = np.array([2])
        gauss_point_normal = np.array([0])

    elif gauss_type == 2:  # noqa: PLR2004
        gauss_weight_normal = np.array([1, 1])
        gauss_point_normal = np.array(
            [
                -0.57735026918962576450914878050195745564760175127012656,
                0.57735026918962576450914878050195745564760175127012656,
            ],
        )

    elif gauss_type == 3:  # noqa: PLR2004
        gauss_weight_normal = np.array(
            [
                0.555555555555555555555555555555555555555555555555555556,
                0.8888888888888888888888888888888888888888888888888888889,
                0.55555555555555555555555555555555555555555555555555556,
            ],
        )
        gauss_point_normal = np.array(
            [
                -0.77459666924148337703585307995647992216658434105831767,
                0,
                0.77459666924148337703585307995647992216658434105831767,
            ],
        )

    elif gauss_type == 4:  # noqa: PLR2004
        gauss_point_normal = np.array(
            [
                -0.86113631159405257522394648889280950509572537962971763,
                -0.33998104358485626480266575910324468720057586977091435,
                0.33998104358485626480266575910324468720057586977091435,
                0.86113631159405257522394648889280950509572537962971763,
            ],
        )
        gauss_weight_normal = np.array(
            [
                0.34785484513745385737306394922199940723534869583389354,
                0.65214515486254614262693605077800059276465130416610645,
                0.65214515486254614262693605077800059276465130416610645,
                0.34785484513745385737306394922199940723534869583389354,
            ],
        )
    elif gauss_type == 5:  # noqa: PLR2004
        gauss_point_normal = np.array(
            [
                -0.90617984593866399279762687829939296512565191076198054,
                -0.53846931010568309103631442070020880496728660690555467,
                0,
                0.53846931010568309103631442070020880496728660690555467,
                0.90617984593866399279762687829939296512565191076198054,
            ],
        )
        gauss_weight_normal = np.array(
            [
                0.23692688505618908751426404071991736264326000220655157,
                0.47862867049936646804129151483563819291229555920582790,
                0.56888888888888888888888888888888888888888888888888889,
                0.47862867049936646804129151483563819291229555920582790,
                0.23692688505618908751426404071991736264326000220655157,
            ],
        )
    elif gauss_type == 6:  # noqa: PLR2004
        gauss_point_normal = np.array(
            [
                -0.93246951420315202781230155449399460913476573771228982,
                -0.66120938646626451366139959501990534700644856439517007,
                -0.23861918608319690863050172168071193541861063014002135,
                0.23861918608319690863050172168071193541861063014002135,
                0.66120938646626451366139959501990534700644856439517007,
                0.93246951420315202781230155449399460913476573771228982,
            ],
        )
        gauss_weight_normal = np.array(
            [
                0.171324492379170345040296142172732893526822501484043982,
                0.360761573048138607569833513837716111661521892746745482,
                0.467913934572691047389870343989550994811655605769210535,
                0.467913934572691047389870343989550994811655605769210535,
                0.360761573048138607569833513837716111661521892746745482,
                0.171324492379170345040296142172732893526822501484043982,
            ],
        )
    elif gauss_type == 8:  # noqa: PLR2004
        gauss_point_normal = np.array(
            [
                -0.9602898564975362316835608685694729904282352343014520,
                -0.79666647741362673959155393647583043683717173161596483,
                -0.5255324099163289858177390491892463490419642431203929,
                -0.1834346424956498049394761423601839806667578129129738,
                0.1834346424956498049394761423601839806667578129129738,
                0.5255324099163289858177390491892463490419642431203929,
                0.7966664774136267395915539364758304368371717316159648,
                0.9602898564975362316835608685694729904282352343014520,
            ],
        )
        gauss_weight_normal = np.array(
            [
                0.101228536290376259152531354309962190115394091051684957,
                0.222381034453374470544355994426240884430130870051249565,
                0.313706645877887287337962201986601313260328999002734938,
                0.362683783378361982965150449277195612194146039894330541,
                0.362683783378361982965150449277195612194146039894330541,
                0.313706645877887287337962201986601313260328999002734938,
                0.222381034453374470544355994426240884430130870051249565,
                0.101228536290376259152531354309962190115394091051684957,
            ],
        )
    else:
        raise Exception("No such Gauss formula")

    gauss_point = gauss_point_normal * h / 2 + ctr
    gauss_weight = gauss_weight_normal * h / 2

    return gauss_point, gauss_weight


# could use numply to compute gauss points and weights


# ==Generte-Legendre-Polys============================================
def legendre_poly(n, x: np.ndarray) -> tuple:
    """Compute the n-th Legendre poly's (orthogonal poly on [-1,1]).

    Return values and derivatives at x.
    nPn(x) = (2n-1)xPn-1(x) - (n-1)Pn-2(x)
    """
    m = len(x)

    polylst = np.ones(m)  # L_0 = 1,
    poly = x  # L_1 = x
    pderlst = np.zeros(m)  # L'_0 = 0
    pder = np.ones(m)  # L'_1 = 1

    if n == 0:
        polyn = polylst
        pdern = pderlst
    elif n == 1:
        polyn = poly
        pdern = pder
    else:
        pdern, polyn = np.zeros(m), np.zeros(m)  # L_N vs L'_n
        for k in range(2, n + 1):  # Three-term recurrence relation:
            polyn = (2 * k - 1) * x * poly / k - (
                k - 1
            ) * polylst / k  # kL_k(x)=(2k-1)xL_{k-1}(x)-(k-1)L_{k-2}(x)
            pdern = pderlst + (2 * k - 1) * poly  # L_k'(x)=L_{k-2}'(x)+(2k-1)L_{k-1}(x)
            polylst = poly
            poly = polyn
            pderlst = pder
            pder = pdern
    return polyn, pdern


# ==Generte-Differential-Matrix=======================================
def gauss_legendre_diff(gauss_type, nodes) -> np.ndarray:
    x, n = nodes, gauss_type
    if gauss_type == 0:
        D = []
    D = np.zeros((n, n))
    _, dy = legendre_poly(n, x)

    for k in range(n):
        for j in range(n):
            if k == j:
                D[k][j] = x[k] / (1 - x[k] ** 2)
            else:
                D[k][j] = dy[k] / dy[j] / (x[k] - x[j])

    return D


# ==================================================================
# https://math.stackexchange.com/questions/809927/first-derivative-of-lagrange-polynomial
def diff_lag_basis_on_nodes(lag_basis_j: int, nodes) -> np.ndarray:
    """Value of differential of j-th (in nodes) Lagrangian basis at all nodes.

    if node = basis, using Logarithmic derivative
    else: Lebniz rule, most terms are zero.
    """
    n = len(nodes)
    diff_L_basis_on_nodes = np.zeros(n)
    for ii in range(n):
        if ii == lag_basis_j:
            # Logarithmic derivative
            res = 0
            for kk in range(n):
                if kk != lag_basis_j:
                    res += 1 / (nodes[lag_basis_j] - nodes[kk])
            diff_L_basis_on_nodes[ii] = res * lagrange_basis(
                lag_basis_j,
                nodes,
                nodes[ii],
            )  # actually 1
        else:
            res = 1
            for kk in range(n):
                if kk not in (lag_basis_j, ii):
                    res = (
                        res * (nodes[ii] - nodes[kk]) / (nodes[lag_basis_j] - nodes[kk])
                    )
            diff_L_basis_on_nodes[ii] = res / (nodes[lag_basis_j] - nodes[ii])
    return diff_L_basis_on_nodes


# ==================================================================
def lagrange_basis(
    lag_basis_j: int,
    nodes: np.ndarray,
    x: float,
) -> float:
    """Given interpolation nodes, compute the j Lagrangian polynomial at x.

    Return ndarray the same size as x
    """
    n = len(nodes)
    Lj_x = 1
    for k in range(n):
        if k != lag_basis_j:
            Lj_x = Lj_x * (x - nodes[k]) / (nodes[lag_basis_j] - nodes[k])
    return Lj_x


# ==================================================================
def diff_lagrange_basis_matrix(nodes) -> np.ndarray:
    """Lagrangian Basis Differential Matrix --- Interpolate Nodes.

    Dij: value of j-th basis on i-th node
    """
    N = len(nodes)
    D = np.zeros((N, N))
    for i in range(N):
        # 第i列是第i个基函数在其余点的导数值
        D[:, i] = diff_lag_basis_on_nodes(i, nodes)
    return D
