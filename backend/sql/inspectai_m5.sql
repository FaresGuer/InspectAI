BEGIN;

CREATE TABLE alembic_version (
    version_num VARCHAR(32) NOT NULL,
    CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num)
);

-- Running upgrade  -> 20261215_m5

CREATE TABLE documents (
    id VARCHAR(64) NOT NULL,
    name VARCHAR(200) NOT NULL,
    path TEXT NOT NULL,
    provenance VARCHAR(500) NOT NULL,
    source_kind VARCHAR(16) NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    deleted_at TIMESTAMP WITH TIME ZONE,
    PRIMARY KEY (id),
    CONSTRAINT ck_documents_source CHECK (source_kind IN ('technical', 'synthetic') AND chunk_count > 0)
);

CREATE INDEX ix_documents_created_at_id ON documents (created_at, id);

CREATE TABLE model_versions (
    id VARCHAR(64) NOT NULL,
    algorithm VARCHAR(32) NOT NULL,
    checkpoint_sha256 VARCHAR(64) NOT NULL,
    image_threshold FLOAT(53) NOT NULL,
    pixel_threshold FLOAT(53) NOT NULL,
    score_semantics TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    PRIMARY KEY (id),
    CONSTRAINT ck_model_versions_thresholds CHECK (image_threshold >= 0 AND pixel_threshold >= 0)
);

CREATE TABLE inspections (
    id UUID NOT NULL,
    model_id VARCHAR(64) NOT NULL,
    image_name VARCHAR(200) NOT NULL,
    image_path TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    input_sha256 VARCHAR(64) NOT NULL,
    classification VARCHAR(16) NOT NULL,
    anomaly_score FLOAT(53) NOT NULL,
    image_threshold FLOAT(53) NOT NULL,
    pixel_threshold FLOAT(53) NOT NULL,
    score_semantics TEXT NOT NULL,
    latency_ms FLOAT(53) NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    above_threshold_pixels INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    PRIMARY KEY (id),
    CONSTRAINT ck_inspections_classification CHECK ((classification = 'anomalous' AND anomaly_score > image_threshold) OR (classification = 'normal' AND anomaly_score <= image_threshold)),
    CONSTRAINT ck_inspections_measurements CHECK (anomaly_score >= 0 AND image_threshold >= 0 AND pixel_threshold >= 0 AND latency_ms >= 0 AND width > 0 AND height > 0 AND above_threshold_pixels BETWEEN 0 AND width * height),
    FOREIGN KEY(model_id) REFERENCES model_versions (id)
);

CREATE INDEX ix_inspections_created_at_id ON inspections (created_at, id);

CREATE INDEX ix_inspections_model_id ON inspections (model_id);

CREATE TABLE reports (
    id UUID NOT NULL,
    inspection_id UUID NOT NULL,
    evidence_status VARCHAR(20) NOT NULL,
    observation TEXT NOT NULL,
    question VARCHAR(1000),
    answer TEXT,
    citations JSONB NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    PRIMARY KEY (id),
    CONSTRAINT ck_reports_evidence CHECK (evidence_status IN ('inspection_only', 'grounded', 'abstained', 'unavailable') AND jsonb_typeof(citations) = 'array'),
    FOREIGN KEY(inspection_id) REFERENCES inspections (id)
);

CREATE INDEX ix_reports_inspection_created_at ON reports (inspection_id, created_at, id);

INSERT INTO alembic_version (version_num) VALUES ('20261215_m5') RETURNING alembic_version.version_num;

-- Running upgrade 20261215_m5 -> 20261219_board

ALTER TABLE inspections ADD COLUMN board_category VARCHAR(4);

UPDATE alembic_version SET version_num='20261219_board' WHERE alembic_version.version_num = '20261215_m5';

COMMIT;

