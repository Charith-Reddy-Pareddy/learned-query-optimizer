// COUNT(*) query for every connected set of relations in a benchmark query.
//
// A C++ port of scripts/subplans.py (parse and subplan_sql) that also does the
// enumeration itself: a set of relations is a sub-plan when join predicates link it,
// which is what the planner considers before asking for estimates. The Python side
// gets the sets from the planner's own log instead; check_cpp_subplans.py compares both.
//
// Reads "qid\tsql\0" records on stdin, writes "qid\trels\tsql\0" records on stdout,
// rels as sorted aliases joined by spaces.
//   make -C cpp && python scripts/check_cpp_subplans.py stats_ceb
#include <cctype>
#include <iostream>
#include <iterator>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using Col = pair<string, string>;  // alias, column

struct Query {
    vector<pair<string, string>> tables;      // alias, table, in FROM order
    vector<set<Col>> classes;                 // columns that are all equal
    vector<pair<set<string>, string>> preds;  // aliases used, predicate text
};

static bool word(char c) { return isalnum((unsigned char)c) || c == '_'; }

static string lower(string s) {
    for (auto& c : s) c = tolower((unsigned char)c);
    return s;
}

static string strip(const string& s) {
    const char* ws = " \t\n\r\f\v";
    size_t b = s.find_first_not_of(ws);
    return b == string::npos ? "" : s.substr(b, s.find_last_not_of(ws) - b + 1);
}

// kw (upper case) starts at w[i], in any case, and is a whole word
static bool keyword(const string& w, size_t i, const string& kw) {
    if (w.size() - i < kw.size()) return false;
    for (size_t k = 0; k < kw.size(); k++)
        if (toupper((unsigned char)w[i + k]) != kw[k]) return false;
    return i + kw.size() == w.size() || !word(w[i + kw.size()]);
}

// Split on top-level AND, leaving those inside strings, parens and BETWEEN alone.
static vector<string> split_and(const string& w) {
    vector<string> parts;
    string cur;
    int depth = 0;
    bool in_str = false, between = false;
    for (size_t i = 0; i < w.size();) {
        char c = w[i];
        if (c == '\'') in_str = !in_str;
        if (!in_str) {
            depth += (c == '(') - (c == ')');
            bool top = depth == 0 && (i == 0 || !word(w[i - 1]));
            if (top && keyword(w, i, "BETWEEN")) {
                between = true;
            } else if (top && keyword(w, i, "AND")) {
                if (between) {
                    between = false;
                } else {
                    parts.push_back(strip(cur));
                    cur.clear();
                    i += 3;
                    continue;
                }
            }
        }
        cur += c;
        i++;
    }
    parts.push_back(strip(cur));
    return parts;
}

static Query parse(string sql) {
    static const regex from_where(R"(\bFROM\b([\s\S]*?)\bWHERE\b([\s\S]*))", regex::icase);
    static const regex equi(R"((\w+)\.(\w+)\s*=\s*(\w+)\.(\w+))");
    static const regex quoted("'(?:[^']|'')*'"), used_col(R"(\b(\w+)\.\w+)");
    sql = strip(sql);
    while (!sql.empty() && sql.back() == ';') sql.pop_back();
    smatch m;
    regex_search(sql, m, from_where);

    Query q;
    set<string> aliases;
    stringstream items(m[1].str());
    for (string item; getline(items, item, ',');) {
        istringstream words(item);
        vector<string> ws{istream_iterator<string>(words), {}};
        string alias = lower(ws.back()), table = lower(ws.front());
        if (aliases.insert(alias).second) q.tables.push_back({alias, table});
        else for (auto& t : q.tables) if (t.first == alias) t.second = table;
    }

    for (const string& p : split_and(m[2].str())) {
        smatch e;
        if (regex_match(p, e, equi) && aliases.count(lower(e[1])) && aliases.count(lower(e[3]))) {
            set<Col> merged{{lower(e[1]), lower(e[2])}, {lower(e[3]), lower(e[4])}};
            vector<set<Col>> rest;
            for (auto& c : q.classes) {
                bool hit = false;
                for (auto& x : merged) hit = hit || c.count(x);
                if (hit) merged.insert(c.begin(), c.end());
                else rest.push_back(c);
            }
            rest.push_back(merged);
            q.classes = rest;
        } else {
            string bare = regex_replace(p, quoted, "''");
            set<string> used;
            for (sregex_iterator it(bare.begin(), bare.end(), used_col), end; it != end; ++it)
                if (aliases.count(lower((*it)[1]))) used.insert(lower((*it)[1]));
            q.preds.push_back({used, p});
        }
    }
    return q;
}

static string subplan_sql(const Query& q, const set<string>& rels) {
    vector<string> where;
    for (auto& c : q.classes) {
        vector<Col> cols;
        for (auto& x : c) if (rels.count(x.first)) cols.push_back(x);  // already sorted
        for (size_t k = 1; k < cols.size(); k++)
            where.push_back(cols[k - 1].first + "." + cols[k - 1].second + " = " +
                            cols[k].first + "." + cols[k].second);
    }
    for (auto& [used, p] : q.preds) {
        bool inside = true;
        for (auto& u : used) inside = inside && rels.count(u);
        if (inside) where.push_back(p);
    }
    string sql = "SELECT COUNT(*) FROM ";
    bool first = true;
    for (auto& [alias, table] : q.tables)
        if (rels.count(alias)) sql += (first ? "" : ", ") + table + " AS " + alias, first = false;
    for (size_t k = 0; k < where.size(); k++) sql += (k ? " AND " : " WHERE ") + where[k];
    return sql;
}

// Every non-empty set of relations, as a bitmask over q.tables, that join predicates connect.
static vector<unsigned> connected_sets(const Query& q) {
    size_t n = q.tables.size();
    vector<unsigned> adj(n, 0);
    auto link = [&](const set<string>& names) {
        unsigned mask = 0;
        for (size_t i = 0; i < n; i++) if (names.count(q.tables[i].first)) mask |= 1u << i;
        for (size_t i = 0; i < n; i++) if (mask >> i & 1) adj[i] |= mask & ~(1u << i);
    };
    for (auto& c : q.classes) {
        set<string> names;
        for (auto& x : c) names.insert(x.first);
        link(names);
    }
    for (auto& [used, p] : q.preds) link(used);

    vector<unsigned> out;
    for (unsigned s = 1; s < (1u << n); s++) {
        unsigned seen = s & -s, frontier = seen;  // grow from the lowest relation
        while (frontier) {
            unsigned next = 0;
            for (size_t i = 0; i < n; i++) if (frontier >> i & 1) next |= adj[i];
            frontier = next & s & ~seen;
            seen |= frontier;
        }
        if (seen == s) out.push_back(s);
    }
    return out;
}

int main() {
    string input{istreambuf_iterator<char>(cin), {}};
    stringstream records(input);
    for (string rec; getline(records, rec, '\0');) {
        size_t tab = rec.find('\t');
        if (tab == string::npos) continue;
        string qid = rec.substr(0, tab);
        Query q = parse(rec.substr(tab + 1));
        for (unsigned s : connected_sets(q)) {
            set<string> rels;
            for (size_t i = 0; i < q.tables.size(); i++) if (s >> i & 1) rels.insert(q.tables[i].first);
            string names;
            for (auto& r : rels) names += (names.empty() ? "" : " ") + r;
            cout << qid << '\t' << names << '\t' << subplan_sql(q, rels) << '\0';
        }
    }
}
