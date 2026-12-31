#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef enum { END, WORD, IN, OUT, APPEND, LP, RP, PIPE, AND, OR, SEMI, BG } Kind;
typedef struct { Kind kind; char *word; } Token;
typedef struct Node {
    Kind kind;
    struct Node *left, *right;
    char **args;
    char *input, *output;
    int append;
} Node;

/* All tokens, argument strings and nodes live for one complete input line. */
static Token *cursor;
static Node *pool;
static size_t used;
static int bad;

static void *allocate(size_t count, size_t bytes) {
    void *p = calloc(count, bytes);
    if (!p) { perror("calloc"); exit(1); }
    return p;
}

static int tokenize(const char *s, Token *out, char *words) {
    const char *ops = "<>()|&;";
    const Kind kinds[] = {IN, OUT, LP, RP, PIPE, BG, SEMI};
    while (*s) {
        if (isspace((unsigned char)*s)) { ++s; continue; }
        const char *op = strchr(ops, *s);
        if (op) {
            Kind k = kinds[op - ops];
            if (*s == s[1] && strchr(">|&", *s)) {
                k = *s == '>' ? APPEND : (*s == '|' ? OR : AND);
                ++s;
            }
            *out++ = (Token){k, NULL};
            ++s;
            continue;
        }
        *out++ = (Token){WORD, words};
        char quote = 0;
        while (*s && (quote || (!isspace((unsigned char)*s) && !strchr(ops, *s)))) {
            char c = *s++;
            if (c == quote) quote = 0;
            else if (!quote && (c == '\'' || c == '"')) quote = c;
            else if (c == '\\' && quote != '\'') {
                if (!*s) return -1;
                if (quote && !strchr("\"\\$" "\x60", *s)) *words++ = c;
                *words++ = *s++;
            } else *words++ = c;
        }
        if (quote) return -1;
        *words++ = 0;
    }
    out->kind = END;
    return 0;
}

static Node *node(Kind k, Node *left, Node *right) {
    Node *n = &pool[used++];
    *n = (Node){.kind=k, .left=left, .right=right};
    return n;
}

static Node *list(void);
static Node *command(void) {
    Node *n = node(WORD, NULL, NULL);
    if (cursor->kind == LP) {
        ++cursor;
        n->kind = LP;
        n->left = list();
        if (bad || cursor->kind != RP) { bad = 1; return n; }
        ++cursor;
    }
    size_t argc = 0, cap = 0;
    for (;;) {
        Kind k = cursor->kind;
        if (k == WORD && n->kind == WORD) {
            if (argc + 1 >= cap) {
                cap = cap ? 2 * cap : 8;
                char **args = realloc(n->args, cap * sizeof(*args));
                if (!args) { perror("realloc"); exit(1); }
                n->args = args;
            }
            n->args[argc++] = cursor++->word;
            n->args[argc] = NULL;
        } else if (k == IN || k == OUT || k == APPEND) {
            if ((++cursor)->kind != WORD) { bad = 1; break; }
            char **dest = k == IN ? &n->input : &n->output;
            if (*dest) { bad = 1; break; }
            *dest = cursor++->word;
            if (k != IN) n->append = k == APPEND;
        } else break;
    }
    if (n->kind == WORD && !argc) bad = 1;
    return n;
}

static Node *pipeline(void) {
    Node *p = command();
    while (!bad && cursor->kind == PIPE) {
        ++cursor;
        p = node(PIPE, p, command());
    }
    return p;
}

static Node *conditional(void) {
    Node *n = pipeline();
    while (!bad && (cursor->kind == AND || cursor->kind == OR)) {
        Kind k = cursor++->kind;
        n = node(k, n, pipeline());
    }
    return n;
}

static Node *list(void) {
    Node *seq = NULL;
    for (;;) {
        Node *next = conditional();
        Kind sep = cursor->kind;
        if (sep == BG) next = node(BG, next, NULL);
        seq = seq ? node(SEMI, seq, next) : next;
        if (bad || (sep != SEMI && sep != BG)) break;
        ++cursor;
        if (cursor->kind == END || cursor->kind == RP) break;
    }
    return seq;
}

static int join(pid_t pid) {
    int status;
    if (pid < 0) { perror("fork"); return 1; }
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        perror("waitpid");
        return 1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

static void redirect(int fd, const char *path, int flags) {
    if (!path) return;
    int h = open(path, flags, 0666);
    if (h < 0 || dup2(h, fd) < 0) { perror(path); _exit(1); }
    if (h != fd) close(h);
}

static int run(Node *n, int detached);
static void execute(Node *n, int detached) {
    signal(SIGINT, detached ? SIG_IGN : SIG_DFL);
    redirect(STDIN_FILENO, n->input, O_RDONLY);
    redirect(STDOUT_FILENO, n->output, O_WRONLY | O_CREAT | (n->append ? O_APPEND : O_TRUNC));
    if (n->kind == LP) _exit(run(n->left, detached));
    execvp(n->args[0], n->args);
    int e = errno;
    perror(n->args[0]);
    _exit(e == ENOENT ? 127 : 126);
}

/* Start all stages before waiting. Each child inherits at most one read end. */
static int pipes(Node *n, int detached) {
    size_t count = 1;
    for (Node *p = n; p->kind == PIPE; p = p->left) ++count;
    Node **stage = allocate(count, sizeof(*stage));
    pid_t *ids = allocate(count, sizeof(*ids));
    for (size_t i = count - 1; i; --i, n = n->left) stage[i] = n->right;
    stage[0] = n;
    int prev = -1, status = 1;
    size_t started = 0;
    for (size_t i = 0; i < count; ++i) {
        int fd[2] = {-1, -1};
        if (i + 1 < count && pipe(fd) < 0) { perror("pipe"); break; }
        ids[i] = fork();
        if (!ids[i]) {
            if (prev >= 0 && dup2(prev, 0) < 0) _exit(1);
            if (fd[1] >= 0 && dup2(fd[1], 1) < 0) _exit(1);
            if (prev >= 0) close(prev);
            if (fd[0] >= 0) { close(fd[0]); close(fd[1]); }
            execute(stage[i], detached);
        }
        if (prev >= 0) close(prev);
        if (fd[1] >= 0) close(fd[1]);
        prev = fd[0];
        if (ids[i] < 0) { perror("fork"); break; }
        ++started;
    }
    if (prev >= 0) close(prev);
    for (size_t i = 0; i < started; ++i) status = join(ids[i]);
    free(stage);
    free(ids);
    return started == count ? status : 1;
}

static int run(Node *n, int detached) {
    switch (n->kind) {
        case SEMI:
            run(n->left, detached);
            return run(n->right, detached);
        case AND:
        case OR: {
            int status = run(n->left, detached);
            return (status == 0) == (n->kind == AND) ? run(n->right, detached) : status;
        }
        case BG: {
            /* Reap the launcher immediately. Its child runs independently. */
            pid_t pid = fork();
            if (pid) return join(pid);
            signal(SIGINT, SIG_IGN);
            if (setpgid(0, 0) < 0) _exit(1);
            pid = fork();
            if (pid < 0) _exit(1);
            if (pid) _exit(0);
            redirect(0, "/dev/null", O_RDONLY);
            _exit(run(n->left, 1));
        }
        case PIPE: return pipes(n, detached);
        case WORD:
        case LP: {
            pid_t pid = fork();
            if (pid) return join(pid);
            execute(n, detached);
            return 1;
        }
        default: return 2;
    }
}

int main(void) {
    signal(SIGINT, SIG_IGN);
    char *line = NULL;
    size_t capacity = 0;
    int status = 0;
    setvbuf(stdin, NULL, _IONBF, 0);
    for (;;) {
        if (isatty(0)) { fputs("minish$ ", stderr); fflush(stderr); }
        ssize_t size = getline(&line, &capacity, stdin);
        if (size < 0) break;
        if (size && line[size-1] == '\n') line[--size] = 0;
        char *words = allocate(size + 1, 1);
        Token *tokens = allocate(size + 1, sizeof(*tokens));
        pool = allocate(2 * (size_t)size + 3, sizeof(*pool));
        used = 0;
        cursor = tokens;
        bad = tokenize(line, tokens, words);
        Node *tree = !bad && cursor->kind != END ? list() : NULL;
        if (bad || cursor->kind != END) {
            fputs("minish: syntax error\n", stderr);
            status = 2;
        } else if (tree) status = run(tree, 0);
        for (size_t i = 0; i < used; ++i) free(pool[i].args);
        free(pool);
        free(tokens);
        free(words);
    }
    free(line);
    return status;
}
