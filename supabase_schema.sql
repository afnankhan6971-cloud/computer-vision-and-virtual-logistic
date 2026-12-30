-- =============================================================================
-- VisionLogix — Supabase PostgreSQL Schema (8 Tables + Indexes + Dev Seed)
-- Run this entire script ONCE in: Supabase Dashboard -> SQL Editor -> New Query
-- =============================================================================

-- 1. packing_orders
CREATE TABLE IF NOT EXISTS public.packing_orders (
    id              SERIAL PRIMARY KEY,
    order_code      VARCHAR(64) NOT NULL UNIQUE,
    order_name      VARCHAR(255) NOT NULL,
    expected_items  JSONB NOT NULL DEFAULT '[]'::jsonb,
    status          VARCHAR(32) NOT NULL DEFAULT 'pending',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at    TIMESTAMPTZ NULL,
    CONSTRAINT ck_packing_orders_status
        CHECK (status IN ('pending', 'in_progress', 'completed', 'cancelled', 'failed'))
);
CREATE INDEX IF NOT EXISTS ix_packing_orders_order_code ON public.packing_orders (order_code);
CREATE INDEX IF NOT EXISTS ix_packing_orders_status ON public.packing_orders (status);
CREATE INDEX IF NOT EXISTS ix_packing_orders_created_at ON public.packing_orders (created_at);
CREATE INDEX IF NOT EXISTS ix_packing_orders_status_created ON public.packing_orders (status, created_at);

-- 2. packing_events
CREATE TABLE IF NOT EXISTS public.packing_events (
    id              SERIAL PRIMARY KEY,
    order_id        INTEGER NOT NULL REFERENCES public.packing_orders (id) ON DELETE CASCADE,
    detected_item   VARCHAR(128) NOT NULL,
    expected_item   VARCHAR(128) NULL,
    event_type      VARCHAR(32) NOT NULL,
    confidence      DOUBLE PRECISION NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_packing_events_type
        CHECK (event_type IN ('correct', 'incorrect', 'unexpected', 'missing', 'skipped', 'completed')),
    CONSTRAINT ck_packing_events_confidence_range
        CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0))
);
CREATE INDEX IF NOT EXISTS ix_packing_events_order_id ON public.packing_events (order_id);
CREATE INDEX IF NOT EXISTS ix_packing_events_detected_item ON public.packing_events (detected_item);
CREATE INDEX IF NOT EXISTS ix_packing_events_event_type ON public.packing_events (event_type);
CREATE INDEX IF NOT EXISTS ix_packing_events_created_at ON public.packing_events (created_at);
CREATE INDEX IF NOT EXISTS ix_packing_events_order_created ON public.packing_events (order_id, created_at);

-- 3. detection_logs
CREATE TABLE IF NOT EXISTS public.detection_logs (
    id              SERIAL PRIMARY KEY,
    object_class    VARCHAR(100) NOT NULL,
    confidence      DOUBLE PRECISION NOT NULL,
    bounding_box    JSONB NOT NULL,
    model_name      VARCHAR(100) NOT NULL DEFAULT 'yolov8n.pt',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_detection_logs_confidence_range
        CHECK (confidence >= 0.0 AND confidence <= 1.0)
);
CREATE INDEX IF NOT EXISTS ix_detection_logs_object_class ON public.detection_logs (object_class);
CREATE INDEX IF NOT EXISTS ix_detection_logs_created_at ON public.detection_logs (created_at);
CREATE INDEX IF NOT EXISTS ix_detection_logs_class_created ON public.detection_logs (object_class, created_at);

-- 4. warehouse_shelves
CREATE TABLE IF NOT EXISTS public.warehouse_shelves (
    id              SERIAL PRIMARY KEY,
    shelf_code      VARCHAR(32) NOT NULL UNIQUE,
    position_x      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    position_y      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    position_z      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    capacity        DOUBLE PRECISION NOT NULL DEFAULT 100.0,
    occupied_volume DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status          VARCHAR(32) NOT NULL DEFAULT 'available',
    CONSTRAINT ck_warehouse_shelves_capacity_nonneg CHECK (capacity >= 0.0),
    CONSTRAINT ck_warehouse_shelves_occupied_nonneg CHECK (occupied_volume >= 0.0),
    CONSTRAINT ck_warehouse_shelves_status
        CHECK (status IN ('available', 'occupied', 'reserved', 'full', 'maintenance'))
);
CREATE INDEX IF NOT EXISTS ix_warehouse_shelves_shelf_code ON public.warehouse_shelves (shelf_code);
CREATE INDEX IF NOT EXISTS ix_warehouse_shelves_status ON public.warehouse_shelves (status);

-- 5. inventory_items
CREATE TABLE IF NOT EXISTS public.inventory_items (
    id              SERIAL PRIMARY KEY,
    item_name       VARCHAR(255) NOT NULL,
    item_class      VARCHAR(100) NOT NULL,
    quantity        INTEGER NOT NULL DEFAULT 1,
    shelf_id        INTEGER NULL REFERENCES public.warehouse_shelves (id) ON DELETE SET NULL,
    status          VARCHAR(32) NOT NULL DEFAULT 'in_stock',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_inventory_items_quantity_nonneg CHECK (quantity >= 0),
    CONSTRAINT ck_inventory_items_status
        CHECK (status IN ('in_stock', 'reserved', 'allocated', 'packed', 'out_of_stock', 'demo'))
);
CREATE INDEX IF NOT EXISTS ix_inventory_items_item_name ON public.inventory_items (item_name);
CREATE INDEX IF NOT EXISTS ix_inventory_items_item_class ON public.inventory_items (item_class);
CREATE INDEX IF NOT EXISTS ix_inventory_items_shelf_id ON public.inventory_items (shelf_id);
CREATE INDEX IF NOT EXISTS ix_inventory_items_status ON public.inventory_items (status);
CREATE INDEX IF NOT EXISTS ix_inventory_items_created_at ON public.inventory_items (created_at);
CREATE INDEX IF NOT EXISTS ix_inventory_items_shelf_status ON public.inventory_items (shelf_id, status);

-- 6. routing_logs
CREATE TABLE IF NOT EXISTS public.routing_logs (
    id                  SERIAL PRIMARY KEY,
    source_location     VARCHAR(128) NOT NULL,
    destination_shelf   VARCHAR(64) NOT NULL,
    waypoints           JSONB NOT NULL DEFAULT '[]'::jsonb,
    route_distance      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    route_status        VARCHAR(32) NOT NULL DEFAULT 'computed',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_routing_logs_distance_nonneg CHECK (route_distance >= 0.0),
    CONSTRAINT ck_routing_logs_status
        CHECK (route_status IN ('computed', 'in_progress', 'completed', 'blocked', 'failed'))
);
CREATE INDEX IF NOT EXISTS ix_routing_logs_destination_shelf ON public.routing_logs (destination_shelf);
CREATE INDEX IF NOT EXISTS ix_routing_logs_route_status ON public.routing_logs (route_status);
CREATE INDEX IF NOT EXISTS ix_routing_logs_created_at ON public.routing_logs (created_at);
CREATE INDEX IF NOT EXISTS ix_routing_logs_dest_created ON public.routing_logs (destination_shelf, created_at);

-- 7. mistake_predictions
CREATE TABLE IF NOT EXISTS public.mistake_predictions (
    id                  SERIAL PRIMARY KEY,
    predicted_item      VARCHAR(128) NOT NULL,
    expected_item       VARCHAR(128) NULL,
    risk_level          VARCHAR(24) NOT NULL DEFAULT 'low',
    confidence          DOUBLE PRECISION NOT NULL,
    prediction_status   VARCHAR(32) NOT NULL DEFAULT 'active',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_mistake_predictions_risk_level
        CHECK (risk_level IN ('low', 'medium', 'high', 'critical')),
    CONSTRAINT ck_mistake_predictions_confidence_range
        CHECK (confidence >= 0.0 AND confidence <= 1.0),
    CONSTRAINT ck_mistake_predictions_status
        CHECK (prediction_status IN ('active', 'acknowledged', 'resolved', 'false_positive'))
);
CREATE INDEX IF NOT EXISTS ix_mistake_predictions_risk_level ON public.mistake_predictions (risk_level);
CREATE INDEX IF NOT EXISTS ix_mistake_predictions_status ON public.mistake_predictions (prediction_status);
CREATE INDEX IF NOT EXISTS ix_mistake_predictions_created_at ON public.mistake_predictions (created_at);
CREATE INDEX IF NOT EXISTS ix_mistake_predictions_risk_created ON public.mistake_predictions (risk_level, created_at);

-- 8. snapshots
CREATE TABLE IF NOT EXISTS public.snapshots (
    id              SERIAL PRIMARY KEY,
    filename        VARCHAR(255) NOT NULL UNIQUE,
    file_path       VARCHAR(512) NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_snapshots_filename ON public.snapshots (filename);
CREATE INDEX IF NOT EXISTS ix_snapshots_created_at ON public.snapshots (created_at);

-- =============================================================================
-- Seed default 3D Virtual Warehouse shelves (idempotent — safe to re-run)
-- =============================================================================
INSERT INTO public.warehouse_shelves (shelf_code, position_x, position_y, position_z, capacity, occupied_volume, status)
VALUES
    ('A-101', -3.0, 0.6, -1.5,  35000.0, 22750.0, 'occupied'),
    ('A-102', -3.0, 1.8, -1.5,  45000.0,  9000.0, 'available'),
    ('B-201',  0.0, 0.6, -1.5,  60000.0,  6000.0, 'available'),
    ('B-202',  0.0, 1.8, -1.5,  60000.0, 27000.0, 'available'),
    ('C-301',  3.0, 0.6, -1.5, 120000.0, 36000.0, 'available'),
    ('C-302',  3.0, 1.8, -1.5, 120000.0,     0.0, 'available')
ON CONFLICT (shelf_code) DO NOTHING;

-- =============================================================================
-- Row Level Security (RLS)
-- NOTE: Using SUPABASE_ANON_KEY from the Python backend requires policies
-- allowing access (for production, prefer authentication + strict policies
-- OR keep a backend-only SUPABASE_SERVICE_ROLE_KEY which bypasses RLS).
-- The policies below allow the local VisionLogix development app to read/write.
-- =============================================================================
ALTER TABLE public.packing_orders ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.packing_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.detection_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.warehouse_shelves ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.inventory_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.routing_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.mistake_predictions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.snapshots ENABLE ROW LEVEL SECURITY;

DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'packing_orders',
        'packing_events',
        'detection_logs',
        'warehouse_shelves',
        'inventory_items',
        'routing_logs',
        'mistake_predictions',
        'snapshots'
    ]
    LOOP
        EXECUTE format('DROP POLICY IF EXISTS "visionlogix_dev_all_%s" ON public.%I', tbl, tbl);
        EXECUTE format(
            'CREATE POLICY "visionlogix_dev_all_%s" ON public.%I FOR ALL TO anon, authenticated USING (true) WITH CHECK (true)',
            tbl, tbl
        );
    END LOOP;
END $$;
