//! Port of mapdata.py GameMap. Node ids are indices; iteration orders match Python
//! (adjacency sorted by name, BFS discovery order for `within`, info-dict order for team structures).

use crate::json::Json;
use std::collections::HashMap;

pub const AM: usize = 0;
pub const HK: usize = 1;

#[derive(Clone, Debug, PartialEq)]
pub enum StructKind {
    Phase(usize), // a lane structure with this phase type (index into Config::stype_names)
    End,          // merged shrines + patron
}

#[derive(Clone, Debug)]
pub struct NodeInfo {
    pub name: String,
    pub team: Option<usize>,
    pub structure: Option<StructKind>,
    pub lane: Option<String>,
    pub tier: i64,
}

#[derive(Clone, Debug)]
pub struct Lane {
    pub name: String,
    pub path: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct GameMap {
    pub info: Vec<NodeInfo>,
    pub index: HashMap<String, usize>,
    pub adj: Vec<Vec<usize>>,
    pub dist: Vec<Vec<i64>>,             // dist[a][b]
    pub bfs_order: Vec<Vec<(usize, i64)>>, // Python dict order of dist[src]
    pub lanes: Vec<Lane>,                // sorted by lane name (Python lane_names)
    pub end_node: [usize; 2],
    pub team_structs: [Vec<usize>; 2],
}

impl GameMap {
    pub fn from_json(spec: &Json, stype: &dyn Fn(&str) -> Option<usize>) -> Result<GameMap, String> {
        let nodes = spec.req("nodes")?.obj()?;
        let mut info = Vec::new();
        let mut index = HashMap::new();
        for (name, d) in nodes {
            index.insert(name.clone(), info.len());
            let team = match d.get("team") {
                Some(Json::Null) | None => None,
                Some(v) => Some(v.i64()? as usize),
            };
            let structure = match d.get("structure") {
                Some(Json::Str(s)) if !s.is_empty() => {
                    if s == "end" {
                        Some(StructKind::End)
                    } else {
                        Some(StructKind::Phase(stype(s).ok_or_else(|| format!("unknown structure type '{}'", s))?))
                    }
                }
                _ => None,
            };
            let lane = match d.get("lane") {
                Some(Json::Str(s)) => Some(s.clone()),
                _ => None,
            };
            let tier = d.i64_or("tier", 0);
            info.push(NodeInfo { name: name.clone(), team, structure, lane, tier });
        }
        let n = info.len();
        let mut adj = vec![Vec::new(); n];
        for e in spec.req("edges")?.arr()? {
            let e = e.arr()?;
            let a = index[e[0].str()?];
            let b = index[e[1].str()?];
            adj[a].push(b);
            adj[b].push(a);
        }
        for v in adj.iter_mut() {
            v.sort_by(|x, y| info[*x].name.cmp(&info[*y].name));
        }
        let mut dist = vec![vec![i64::MAX; n]; n];
        let mut bfs_order = vec![Vec::new(); n];
        for src in 0..n {
            let mut q = std::collections::VecDeque::new();
            dist[src][src] = 0;
            bfs_order[src].push((src, 0));
            q.push_back(src);
            while let Some(u) = q.pop_front() {
                for &v in &adj[u] {
                    if dist[src][v] == i64::MAX {
                        dist[src][v] = dist[src][u] + 1;
                        bfs_order[src].push((v, dist[src][v]));
                        q.push_back(v);
                    }
                }
            }
        }
        let mut lanes: Vec<Lane> = spec
            .req("lanes")?
            .obj()?
            .iter()
            .map(|(name, p)| {
                Ok(Lane {
                    name: name.clone(),
                    path: p.arr()?.iter().map(|x| Ok(index[x.str()?])).collect::<Result<Vec<_>, String>>()?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        lanes.sort_by(|a, b| a.name.cmp(&b.name));
        let mut end_node = [usize::MAX; 2];
        let mut team_structs: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for (i, d) in info.iter().enumerate() {
            if d.structure.is_some() {
                let t = d.team.ok_or("structure node without a team")?;
                team_structs[t].push(i);
                if d.structure == Some(StructKind::End) {
                    end_node[t] = i;
                }
            }
        }
        Ok(GameMap { info, index, adj, dist, bfs_order, lanes, end_node, team_structs })
    }

    pub fn name(&self, n: usize) -> &str {
        &self.info[n].name
    }

    /// Python within(node, hops): BFS order, nodes at distance <= hops. BFS discovers nodes in
    /// non-decreasing distance, so this is a prefix of the precomputed order (no allocation).
    #[inline]
    pub fn within(&self, node: usize, hops: i64) -> &[(usize, i64)] {
        let o = &self.bfs_order[node];
        &o[..o.partition_point(|(_, h)| *h <= hops)]
    }

    pub fn step_toward(&self, src: usize, dst: usize, hops: i64) -> (usize, i64) {
        let (mut cur, mut used) = (src, 0i64);
        while used < hops && cur != dst {
            let mut best = self.adj[cur][0];
            for &v in &self.adj[cur][1..] {
                let kv = (self.dist[v][dst], &self.info[v].name);
                let kb = (self.dist[best][dst], &self.info[best].name);
                if kv < kb {
                    best = v;
                }
            }
            cur = best;
            used += 1;
        }
        (cur, used)
    }

    pub fn owner(&self, node: usize) -> Option<usize> {
        if self.info[node].structure.is_some() {
            self.info[node].team
        } else {
            None
        }
    }

    pub fn structure(&self, node: usize) -> Option<&StructKind> {
        self.info[node].structure.as_ref()
    }
}
