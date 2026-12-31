#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef double (*fn)(double);
extern double f1(double), f2(double), f3(double);
extern double df1(double), df2(double), df3(double);

/* Return the number of steps, or -1 if the interval is unsuitable. */
int root(fn f, fn g, double a, double b, double eps, double *x) {
    double left = f(a) - g(a), right = f(b) - g(b);
    if (!(a < b && eps > 0) || !isfinite(left) || !isfinite(right)) return -1;
    if (!left || !right) {
        *x = !left ? a : b;
        return 0;
    }
    if (signbit(left) == signbit(right)) return -1;
    for (int i = 0; i < 256; ++i) {
        *x = a + (b - a) / 2;
        if (b - a <= 2 * eps) return i;
#ifdef CHORD
        /* Only accept an interpolated point if the bracket shrinks by at least 25%. */
        double t = left / (left - right);
        if (t > 0.25 && t < 0.75) *x = a + t * (b - a);
#endif
        double y = f(*x) - g(*x);
        if (!isfinite(y)) return -1;
        if (y == 0) return i + 1;
        if (signbit(left) == signbit(y)) {
            a = *x;
            left = y;
        } else {
            b = *x;
            right = y;
        }
    }
    return -1;
}

static double simpson(fn f, double a, double b, int n) {
    double h = (b - a) / n, sum = f(a) + f(b);
    for (int i = 1; i < n; ++i)
        sum += (i % 2 ? 4 : 2) * f(a + i * h);
    return h * sum / 3;
}

double integral(fn f, double a, double b, double eps) {
    if (!(eps > 0)) return NAN;
    double prev = simpson(f, a, b, 2);
    for (int n = 4; n <= (1 << 20); n *= 2) {
        double next = simpson(f, a, b, n);
        if (!isfinite(next)) return NAN;
        /* The leading error term is proportional to h^4. */
        if (fabs(next - prev) <= 15 * eps) return next;
        prev = next;
    }
    return NAN;
}

static double square(double x) { return x*x; }
static double zero(double x) { (void)x; return 0; }
static double two(double x) { (void)x; return 2; }

static int test(void) {
    double x;
    int ok = root(square, two, 1, 2, 1e-10, &x) >= 0 && fabs(x - sqrt(2)) < 1e-10
        && root(square, zero, 0, 2, 1e-10, &x) == 0 && x == 0
        && root(square, two, 2, 3, 1e-10, &x) == -1
        && fabs(integral(square, 0, 3, 1e-9) - 9) < 1e-9
        && fabs(integral(sin, 0, acos(-1), 1e-9) - 2) < 1e-9
        && fabs(integral(f3, 2, 1, 1e-9) + 5*log(2)) < 1e-9
        && df1(1) == -0.375 && df2(1) == 2.5 && df3(2) == -1.25;
    puts(ok ? "Numerical tests passed" : "Numerical tests failed");
    return !ok;
}

int main(int argc, char **argv) {
    int points = 0, steps = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--roots")) points = 1;
        else if (!strcmp(argv[i], "--iterations")) steps = 1;
        else if (!strcmp(argv[i], "--test")) return test();
        else {
            puts("Usage: integrate [--roots] [--iterations] | --test | --help");
            return strcmp(argv[i], "--help") ? 2 : 0;
        }
    }
    fn pairs[3][2] = {{f1,f3}, {f2,f3}, {f1,f2}};
    const char *names[] = {"f1/f3", "f2/f3", "f1/f2"};
    double lo[] = {1,4,5}, x[3];
    for (int i = 0; i < 3; ++i) {
        int n = root(pairs[i][0], pairs[i][1], lo[i], lo[i]+1, 1e-10, &x[i]);
        if (n < 0) {
            fprintf(stderr, "Cannot bracket %s\n", names[i]);
            return EXIT_FAILURE;
        }
        if (points) printf("%s x=%.10f y=%.10f\n", names[i], x[i], pairs[i][0](x[i]));
        if (steps) printf("%s iterations=%d\n", names[i], n);
    }
    /* The lower boundary changes from f3 to f2 at x[1]. */
    double area = integral(f1, x[0], x[2], 1e-9)
                - integral(f3, x[0], x[1], 1e-9)
                - integral(f2, x[1], x[2], 1e-9);
    if (!isfinite(area)) return EXIT_FAILURE;
    printf("area=%.10f\n", area);
    return 0;
}
