#![allow(deprecated)]

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;
use std::sync::atomic::AtomicBool;

use common::ambient;
use common::budget::ResourcePermit;
use common::flags::FeatureFlags;
use common::progress_tracker::ProgressTracker;
use common::types::{PointOffsetType, ScoredPointOffset};
use rand::SeedableRng;
use rand::prelude::StdRng;
use serde::{Deserialize, Serialize};

use crate::data_types::index::{
    IntegerIndexParams, IntegerIndexType, KeywordIndexParams, KeywordIndexType,
};
use crate::data_types::vectors::{DEFAULT_VECTOR_NAME, QueryVector, only_default_vector};
use crate::entry::entry_point::{NonAppendableSegmentEntry, SegmentEntry};
use crate::index::VectorIndexRead;
use crate::index::hnsw_index::entry_points::EntryPoint;
use crate::index::hnsw_index::graph_layers::{
    SearchTraceEvent, begin_search_trace, take_search_trace,
};
use crate::index::hnsw_index::hnsw::{HNSWIndex, HnswIndexOpenArgs};
use crate::json_path::JsonPath;
use crate::payload_json;
use crate::segment_constructor::VectorIndexBuildArgs;
use crate::segment_constructor::simple_segment_constructor::build_simple_segment;
use crate::types::{
    Condition, Distance, FieldCondition, Filter, HnswConfig, HnswGlobalConfig, Match,
    PayloadFieldSchema, PayloadSchemaParams, Range, SearchParams,
};

const DIM: usize = 3;
const M: usize = 16;
const EF_CONSTRUCT: usize = 100;
const PAYLOAD_M: usize = 16;
const HNSW_EF: usize = 100;
const BUILD_SEED: u64 = 42;
const COUNTRY_FIELD: &str = "country";
const POPULATION_FIELD: &str = "population";
/// Qdrant's threshold is in KB of vectors: 2 KB of 12-byte vectors is 170 points. A filter that
/// matches fewer points is a full scan, and only payload values (countries, population ranges)
/// with at least that many points get extra payload-block links.
const FULL_SCAN_THRESHOLD_KB: usize = 2;
const FULL_SCAN_THRESHOLD_POINTS: usize = FULL_SCAN_THRESHOLD_KB * 1024 / (DIM * 4);

#[derive(Deserialize)]
struct City {
    name: String,
    lat: f64,
    lon: f64,
    #[serde(default)]
    population: i64,
}

#[derive(Serialize)]
struct ConfigExport {
    distance: &'static str,
    m: usize,
    m0: usize,
    ef_construct: usize,
    hnsw_ef: usize,
    payload_m: usize,
    full_scan_threshold: usize,
    full_scan_threshold_kb: usize,
    build_seed: u64,
}

#[derive(Serialize)]
struct ScoredPointExport {
    idx: PointOffsetType,
    score: f32,
}

impl From<ScoredPointOffset> for ScoredPointExport {
    fn from(point: ScoredPointOffset) -> Self {
        Self {
            idx: point.idx,
            score: point.score,
        }
    }
}

#[derive(Serialize)]
struct ExpectedCase {
    query: String,
    /// Empty for a population filter.
    country: String,
    /// `population >= this`, for a population filter.
    population_gte: Option<i64>,
    approximate: Vec<ScoredPointExport>,
    exact: Vec<ScoredPointExport>,
}

#[derive(Serialize)]
struct GraphExport {
    format_version: usize,
    provenance: Provenance,
    config: ConfigExport,
    main_entry_points: Vec<EntryPoint>,
    extra_entry_points: Vec<EntryPoint>,
    /// Per point, per level. A non-negative value is a main-graph edge. `-(id + 1)` is an edge
    /// added by a payload-block graph and absent from the same-seed main graph.
    levels: Vec<Vec<Vec<i64>>>,
    sf_japan_trace: Vec<SearchTraceEvent>,
    expected_cases: Vec<ExpectedCase>,
    /// Per point, the `population` payload value.
    populations: Vec<i64>,
}

#[derive(Serialize)]
struct Provenance {
    qdrant_commit: String,
    dataset: String,
    points: usize,
    note: &'static str,
}

fn vector(lat: f64, lon: f64) -> Vec<f32> {
    let lat = lat.to_radians();
    let lon = lon.to_radians();
    vec![
        (lat.cos() * lon.cos()) as f32,
        (lat.cos() * lon.sin()) as f32,
        lat.sin() as f32,
    ]
}

fn country(name: &str) -> &str {
    name.rsplit_once(", ").map_or(name, |(_, country)| country)
}

fn country_filter(value: &str) -> Filter {
    Filter::new_must(Condition::Field(FieldCondition::new_match(
        JsonPath::new(COUNTRY_FIELD),
        Match::from(value.to_owned()),
    )))
}

fn population_filter(gte: i64) -> Filter {
    Filter::new_must(Condition::Field(FieldCondition::new_range(
        JsonPath::new(POPULATION_FIELD),
        Range {
            lt: None,
            gt: None,
            gte: Some((gte as f64).into()),
            lte: None,
        },
    )))
}

fn build_index(segment: &crate::segment::Segment, path: &Path, payload_m: usize) -> HNSWIndex {
    let stopped = AtomicBool::new(false);
    let mut rng = StdRng::seed_from_u64(BUILD_SEED);
    let vector_data = &segment.vector_data[DEFAULT_VECTOR_NAME];
    let mut permit = ResourcePermit::dummy(1);

    HNSWIndex::build(
        HnswIndexOpenArgs {
            path,
            id_tracker: segment.id_tracker.clone(),
            vector_storage: vector_data.vector_storage.clone(),
            quantized_vectors: vector_data.quantized_vectors.clone(),
            payload_index: segment.payload_index.clone(),
            hnsw_config: HnswConfig {
                memory: None,
                m: M,
                ef_construct: Some(EF_CONSTRUCT),
                full_scan_threshold: FULL_SCAN_THRESHOLD_KB,
                max_indexing_threads: 1,
                on_disk: Some(false),
                payload_m: Some(payload_m),
                inline_storage: None,
                indexing_algorithm: None,
                indexing_effort: None,
            },
        },
        VectorIndexBuildArgs {
            permit: &mut permit,
            old_indices: &[],
            gpu_device: None,
            rng: &mut rng,
            stopped: &stopped,
            hnsw_global_config: &HnswGlobalConfig::default(),
            feature_flags: FeatureFlags::default(),
            inline_vectors: false,
            progress: ProgressTracker::new_for_test(),
        },
    )
    .unwrap()
}

fn search(
    index: &HNSWIndex,
    query: Vec<f32>,
    filter: &Filter,
    exact: bool,
) -> Vec<ScoredPointOffset> {
    index
        .search(
            &[&QueryVector::from(query)],
            Some(filter),
            5,
            Some(&SearchParams {
                hnsw_ef: Some(HNSW_EF),
                exact,
                ..Default::default()
            }),
            &Default::default(),
        )
        .unwrap()
        .pop()
        .unwrap()
}

#[test]
#[ignore = "exports the city graph fixture used by the filtered-HNSW visualization"]
fn export_city_filtered_graph() {
    let fixture_path = std::env::var("QDRANT_CITY_FIXTURE").expect("QDRANT_CITY_FIXTURE");
    let output_path = std::env::var("QDRANT_GRAPH_OUTPUT").expect("QDRANT_GRAPH_OUTPUT");
    let qdrant_commit = std::env::var("QDRANT_SOURCE_COMMIT").unwrap_or_else(|_| "unknown".into());

    let cities: Vec<City> =
        serde_json::from_reader(BufReader::new(File::open(&fixture_path).unwrap())).unwrap();
    assert_eq!(cities.len(), 10_000);

    let _scope = ambient::test_guard();
    let segment_dir = tempfile::Builder::new()
        .prefix("city_segment")
        .tempdir()
        .unwrap();
    let base_hnsw_dir = tempfile::Builder::new()
        .prefix("city_hnsw_base")
        .tempdir()
        .unwrap();
    let filtered_hnsw_dir = tempfile::Builder::new()
        .prefix("city_hnsw_filtered")
        .tempdir()
        .unwrap();

    let mut segment = build_simple_segment(segment_dir.path(), DIM, Distance::Euclid).unwrap();
    for (id, city) in cities.iter().enumerate() {
        segment
            .upsert_point(
                id as u64,
                (id as u64).into(),
                only_default_vector(&vector(city.lat, city.lon)),
            )
            .unwrap();
        let payload =
            payload_json! {COUNTRY_FIELD: country(&city.name), POPULATION_FIELD: city.population};
        segment
            .set_full_payload(id as u64, (id as u64).into(), &payload)
            .unwrap();
    }

    let schema =
        PayloadFieldSchema::FieldParams(PayloadSchemaParams::Keyword(KeywordIndexParams {
            r#type: KeywordIndexType::Keyword,
            is_tenant: None,
            on_disk: None,
            memory: None,
            enable_hnsw: Some(true),
            prefix: None,
            nested: None,
        }));
    segment
        .create_field_index(
            cities.len() as u64 + 1,
            &JsonPath::new(COUNTRY_FIELD),
            Some(&schema),
        )
        .unwrap();

    let population_schema =
        PayloadFieldSchema::FieldParams(PayloadSchemaParams::Integer(IntegerIndexParams {
            r#type: IntegerIndexType::Integer,
            lookup: Some(false),
            range: Some(true),
            is_principal: None,
            on_disk: None,
            memory: None,
            enable_hnsw: Some(true),
            nested: None,
        }));
    segment
        .create_field_index(
            cities.len() as u64 + 2,
            &JsonPath::new(POPULATION_FIELD),
            Some(&population_schema),
        )
        .unwrap();

    let base = build_index(&segment, base_hnsw_dir.path(), 0);
    let filtered = build_index(&segment, filtered_hnsw_dir.path(), PAYLOAD_M);
    let base_graph = base.graph();
    let graph = filtered.graph();

    let mut levels = Vec::with_capacity(cities.len());
    for id in 0..cities.len() as PointOffsetType {
        let max_level = graph.links.point_level(id);
        assert_eq!(max_level, base_graph.links.point_level(id));
        let mut point_levels = Vec::with_capacity(max_level + 1);
        for level in 0..=max_level {
            let base_links: HashSet<_> = base_graph.links.links(id, level).collect();
            let encoded = graph
                .links
                .links(id, level)
                .map(|neighbor| {
                    if base_links.contains(&neighbor) {
                        i64::from(neighbor)
                    } else {
                        -(i64::from(neighbor) + 1)
                    }
                })
                .collect();
            point_levels.push(encoded);
        }
        levels.push(point_levels);
    }

    // (query, lat, lon, country, population_gte): one of the last two is set
    let cases: [(&str, f64, f64, &str, Option<i64>); 10] = [
        ("San Francisco", 37.77493, -122.41942, "Japan", None),
        ("London", 51.50853, -0.12574, "Japan", None),
        ("Tokyo", 35.6895, 139.69171, "United States", None),
        ("San Francisco", 37.77493, -122.41942, "Germany", None),
        ("San Francisco", 37.77493, -122.41942, "Aland Islands", None),
        ("San Francisco", 37.77493, -122.41942, "", Some(1_000_000)),
        ("London", 51.50853, -0.12574, "", Some(1_000_000)),
        ("Tokyo", 35.6895, 139.69171, "", Some(500_000)),
        ("San Francisco", 37.77493, -122.41942, "", Some(100_000)),
        ("San Francisco", 37.77493, -122.41942, "", Some(5_000_000)),
    ];

    let mut expected_cases = Vec::new();
    let mut sf_japan_trace = Vec::new();
    for (query_name, lat, lon, filter_country, population_gte) in cases {
        let filter = match population_gte {
            Some(gte) => population_filter(gte),
            None => country_filter(filter_country),
        };
        let query = vector(lat, lon);
        if query_name == "San Francisco" && filter_country == "Japan" {
            begin_search_trace();
        }
        let approximate = search(&filtered, query.clone(), &filter, false);
        if query_name == "San Francisco" && filter_country == "Japan" {
            sf_japan_trace = take_search_trace();
        }
        let exact = search(&filtered, query, &filter, true);
        if query_name == "San Francisco" && filter_country == "Japan" {
            assert_eq!(
                approximate
                    .iter()
                    .map(|point| point.idx)
                    .collect::<Vec<_>>(),
                exact.iter().map(|point| point.idx).collect::<Vec<_>>(),
                "the demo query must match exact search at top 5",
            );
        }
        expected_cases.push(ExpectedCase {
            query: query_name.to_owned(),
            country: filter_country.to_owned(),
            population_gte,
            approximate: approximate
                .into_iter()
                .map(ScoredPointExport::from)
                .collect(),
            exact: exact.into_iter().map(ScoredPointExport::from).collect(),
        });
    }

    let export = GraphExport {
        format_version: 1,
        provenance: Provenance {
            qdrant_commit,
            dataset: Path::new(&fixture_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            points: cities.len(),
            note: "Built by Qdrant HNSWIndex::build with keyword index `country` and integer range index `population`, full_scan_threshold 2 KB (170 points).",
        },
        config: ConfigExport {
            distance: "Euclid on unit-sphere coordinates",
            m: M,
            m0: 2 * M,
            ef_construct: EF_CONSTRUCT,
            hnsw_ef: HNSW_EF,
            payload_m: PAYLOAD_M,
            full_scan_threshold: FULL_SCAN_THRESHOLD_POINTS,
            full_scan_threshold_kb: FULL_SCAN_THRESHOLD_KB,
            build_seed: BUILD_SEED,
        },
        main_entry_points: graph.entry_points.main_points().to_vec(),
        extra_entry_points: graph.entry_points.extra_points(),
        levels,
        sf_japan_trace,
        expected_cases,
        populations: cities.iter().map(|city| city.population).collect(),
    };

    serde_json::to_writer(BufWriter::new(File::create(output_path).unwrap()), &export).unwrap();
}
