-- SutraDB Cloud Control Plane Schema (Supabase / PostgreSQL)
-- Safe idempotent migration for new installs and existing deployments.

create extension if not exists pgcrypto;

-- 1. User profiles & tenant isolation metadata
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  github_username text,
  avatar_url text,
  tenant_namespace text not null unique,
  tier text not null default 'hobby',
  max_docs int not null default 50000,
  max_collections int not null default 3,
  max_qps int not null default 10,
  first_name text,
  last_name text,
  workspace_name text,
  use_case text,
  secondary_email text,
  theme_preference text not null default 'dark',
  onboarding_completed boolean not null default false,
  created_at timestamptz not null default now()
);

-- Backward-compatible column migrations for existing databases
alter table public.profiles add column if not exists first_name text;
alter table public.profiles add column if not exists last_name text;
alter table public.profiles add column if not exists workspace_name text;
alter table public.profiles add column if not exists use_case text;
alter table public.profiles add column if not exists secondary_email text;
alter table public.profiles add column if not exists theme_preference text not null default 'dark';

do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'profiles_theme_preference_check'
      and conrelid = 'public.profiles'::regclass
  ) then
    alter table public.profiles
      add constraint profiles_theme_preference_check
      check (theme_preference in ('dark', 'light', 'system'));
  end if;
end
$$;

-- Existing users before Batch 2 are treated as onboarded; all new sign-ups start with false.
do $$
begin
  if not exists (
    select 1
    from information_schema.columns
    where table_schema = 'public'
      and table_name = 'profiles'
      and column_name = 'onboarding_completed'
  ) then
    alter table public.profiles
      add column onboarding_completed boolean not null default false;
    update public.profiles set onboarding_completed = true;
  end if;
end
$$;

-- 2. API key metadata only (raw secrets are returned once by sutradb-server and never stored)
create table if not exists public.api_keys (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles(id) on delete cascade,
  sutra_key_id text not null unique,
  key_prefix text not null,
  name text not null,
  role text not null default 'admin',
  revoked_at timestamptz,
  created_at timestamptz not null default now()
);

alter table public.api_keys add column if not exists role text not null default 'admin';

do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'api_keys_role_check'
      and conrelid = 'public.api_keys'::regclass
  ) then
    alter table public.api_keys
      add constraint api_keys_role_check
      check (role in ('read', 'admin'));
  end if;
end
$$;

create index if not exists api_keys_user_created_idx
  on public.api_keys (user_id, created_at desc);

-- 3. Pro tier upgrade inquiries
create table if not exists public.upgrade_requests (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles(id) on delete cascade,
  target_tier text not null default 'pro',
  use_case text not null,
  status text not null default 'pending',
  created_at timestamptz not null default now()
);

create index if not exists upgrade_requests_user_created_idx
  on public.upgrade_requests (user_id, created_at desc);

do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'upgrade_requests_status_check'
      and conrelid = 'public.upgrade_requests'::regclass
  ) then
    alter table public.upgrade_requests
      add constraint upgrade_requests_status_check
      check (status in ('pending', 'approved', 'rejected'));
  end if;

  if not exists (
    select 1
    from pg_constraint
    where conname = 'upgrade_requests_target_tier_check'
      and conrelid = 'public.upgrade_requests'::regclass
  ) then
    alter table public.upgrade_requests
      add constraint upgrade_requests_target_tier_check
      check (target_tier in ('pro', 'scale'));
  end if;

  if not exists (
    select 1
    from pg_constraint
    where conname = 'upgrade_requests_use_case_length_check'
      and conrelid = 'public.upgrade_requests'::regclass
  ) then
    alter table public.upgrade_requests
      add constraint upgrade_requests_use_case_length_check
      check (char_length(use_case) <= 2000);
  end if;
end
$$;

-- 4. Slug generator helper for clean slug-xxxx workspace IDs
create or replace function public.generate_workspace_slug(p_seed text, p_user_id uuid)
returns text
language plpgsql
security definer
set search_path = public
as $$
declare
  v_slug text;
  v_suffix text;
  v_candidate text;
  v_attempt int := 0;
begin
  v_slug := lower(regexp_replace(coalesce(p_seed, ''), '[^a-z0-9]+', '-', 'g'));
  v_slug := trim(both '-' from v_slug);
  v_slug := trim(trailing '-' from left(v_slug, 24));
  if length(v_slug) < 3 then
    v_slug := rpad(coalesce(nullif(v_slug, ''), 'ws'), 3, 'x');
  end if;

  loop
    if v_attempt = 0 then
      v_suffix := substr(replace(p_user_id::text, '-', ''), 1, 4);
    elsif v_attempt < 25 then
      v_suffix := substr(replace(gen_random_uuid()::text, '-', ''), 1, 4);
    else
      v_suffix := substr(replace(gen_random_uuid()::text, '-', ''), 1, 8);
    end if;
    v_candidate := v_slug || '-' || v_suffix;
    exit when not exists (
      select 1 from public.profiles where tenant_namespace = v_candidate
    ) or v_attempt >= 30;
    v_attempt := v_attempt + 1;
  end loop;

  return v_candidate;
end;
$$;

revoke all on function public.generate_workspace_slug(text, uuid) from public, anon, authenticated;

-- 5. Auto-provision tenant profile on OAuth (GitHub/Google) or Email sign-up
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
  v_username text;
  v_full_name text;
  v_first_name text;
  v_last_name text;
  v_avatar text;
  v_seed text;
  v_namespace text;
begin
  v_username := coalesce(
    nullif(trim(new.raw_user_meta_data ->> 'user_name'), ''),
    nullif(trim(new.raw_user_meta_data ->> 'preferred_username'), ''),
    nullif(trim(new.raw_user_meta_data ->> 'name'), ''),
    nullif(split_part(coalesce(new.email, ''), '@', 1), '')
  );
  v_full_name := trim(
    coalesce(
      nullif(trim(new.raw_user_meta_data ->> 'full_name'), ''),
      nullif(trim(new.raw_user_meta_data ->> 'name'), ''),
      ''
    )
  );
  if v_full_name <> '' then
    v_first_name := split_part(v_full_name, ' ', 1);
    if position(' ' in v_full_name) > 0 then
      v_last_name := trim(substr(v_full_name, position(' ' in v_full_name) + 1));
    end if;
  end if;

  v_avatar := coalesce(
    nullif(trim(new.raw_user_meta_data ->> 'avatar_url'), ''),
    nullif(trim(new.raw_user_meta_data ->> 'picture'), '')
  );
  v_seed := coalesce(
    v_username,
    nullif(split_part(coalesce(new.email, ''), '@', 1), ''),
    'workspace'
  );
  v_namespace := public.generate_workspace_slug(v_seed, new.id);

  insert into public.profiles (
    id,
    github_username,
    avatar_url,
    first_name,
    last_name,
    workspace_name,
    tenant_namespace,
    tier,
    max_docs,
    max_collections,
    max_qps,
    theme_preference,
    onboarding_completed
  )
  values (
    new.id,
    v_username,
    v_avatar,
    nullif(v_first_name, ''),
    nullif(v_last_name, ''),
    coalesce(v_username || '''s Workspace', 'Personal Workspace'),
    v_namespace,
    'hobby',
    50000,
    3,
    10,
    'dark',
    false
  )
  on conflict (id) do nothing;

  return new;
end;
$$;

revoke all on function public.handle_new_user() from public, anon, authenticated;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user();

-- 5b. Security-definer owner check (reads immutable auth.identities directly; prevents RLS recursion & metadata spoofing)
create or replace function public.is_sutra_owner()
returns boolean
language sql
stable
security definer
set search_path = public, auth
as $$
  select exists (
    select 1
    from auth.identities i
    where i.user_id = auth.uid()
      and i.provider = 'github'
      and lower(
        coalesce(
          nullif(i.identity_data ->> 'user_name', ''),
          nullif(i.identity_data ->> 'preferred_username', '')
        )
      ) = 'sam-codesai'
  );
$$;

revoke all on function public.is_sutra_owner() from public, anon;
grant execute on function public.is_sutra_owner() to authenticated;

-- 6. Guard profile updates: block quota/tier escalation, handle spoofing & lock tenant_namespace once onboarded or keys exist
create or replace function public.guard_profile_update()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  -- Allow privileged SQL editor / service_role migrations while protecting end-user sessions
  if auth.uid() is not null and coalesce(auth.role(), '') <> 'service_role' then
    if new.tier is distinct from old.tier
      or new.max_docs is distinct from old.max_docs
      or new.max_collections is distinct from old.max_collections
      or new.max_qps is distinct from old.max_qps then
      raise exception 'Cannot modify tier or quota fields directly.';
    end if;

    if new.github_username is distinct from old.github_username
      and not public.is_sutra_owner() then
      raise exception 'github_username cannot be modified directly.';
    end if;

    if old.onboarding_completed and not new.onboarding_completed then
      raise exception 'onboarding_completed cannot be reverted after completion.';
    end if;

    if new.tenant_namespace is distinct from old.tenant_namespace then
      if old.onboarding_completed then
        raise exception 'Workspace ID cannot be modified after onboarding is completed.';
      end if;

      if new.tenant_namespace !~ '^[a-z0-9][a-z0-9-]{2,28}-[a-z0-9]{4}$' then
        raise exception 'Workspace ID must match slug-xxxx format (3-29 lowercase alphanumeric/hyphen chars plus -xxxx suffix).';
      end if;

      if exists (select 1 from public.api_keys where user_id = old.id) then
        raise exception 'Workspace ID cannot be changed once API keys have been created.';
      end if;
    end if;
  end if;

  return new;
end;
$$;

revoke all on function public.guard_profile_update() from public, anon, authenticated;

drop trigger if exists protect_profile_fields on public.profiles;
create trigger protect_profile_fields
  before update on public.profiles
  for each row execute function public.guard_profile_update();

-- 6b. Guard profile inserts: force Hobby defaults, safe tenant_namespace format, and prevent github_username spoofing
create or replace function public.guard_profile_insert()
returns trigger
language plpgsql
security definer
set search_path = public, auth
as $$
declare
  v_real_github text;
begin
  if auth.uid() is not null and coalesce(auth.role(), '') <> 'service_role' then
    new.tier := 'hobby';
    new.max_docs := 50000;
    new.max_collections := 3;
    new.max_qps := 10;
    new.onboarding_completed := false;

    if new.tenant_namespace is null
       or new.tenant_namespace !~ '^[a-z0-9][a-z0-9-]{2,28}-[a-z0-9]{4}$' then
      new.tenant_namespace := public.generate_workspace_slug(
        coalesce(nullif(trim(new.workspace_name), ''), nullif(trim(new.github_username), ''), 'workspace'),
        auth.uid()
      );
    end if;

    select nullif(trim(i.identity_data ->> 'user_name'), '')
      into v_real_github
      from auth.identities i
      where i.user_id = auth.uid()
        and i.provider = 'github'
      order by i.created_at asc
      limit 1;

    if v_real_github is not null then
      new.github_username := v_real_github;
    elsif lower(coalesce(trim(new.github_username), '')) = 'sam-codesai' then
      new.github_username := null;
    end if;
  end if;

  return new;
end;
$$;

revoke all on function public.guard_profile_insert() from public, anon, authenticated;

drop trigger if exists protect_profile_insert on public.profiles;
create trigger protect_profile_insert
  before insert on public.profiles
  for each row execute function public.guard_profile_insert();

-- 6c. Guard upgrade_requests inserts: force pending status for non-service_role sessions & atomically cap pending requests at 3
create or replace function public.guard_upgrade_request_insert()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
  v_pending_count int;
begin
  if auth.uid() is not null and coalesce(auth.role(), '') <> 'service_role' then
    new.status := 'pending';
  end if;

  if new.status = 'pending' then
    perform pg_advisory_xact_lock(hashtext('upgrade_requests:' || new.user_id::text));
    select count(*)
      into v_pending_count
      from public.upgrade_requests
      where user_id = new.user_id
        and status = 'pending';
    if v_pending_count >= 3 then
      raise exception 'Pending upgrade request limit reached (max 3 pending requests).'
        using errcode = '22023';
    end if;
  end if;

  return new;
end;
$$;

revoke all on function public.guard_upgrade_request_insert() from public, anon, authenticated;

drop trigger if exists protect_upgrade_request_insert on public.upgrade_requests;
create trigger protect_upgrade_request_insert
  before insert on public.upgrade_requests
  for each row execute function public.guard_upgrade_request_insert();

-- 6d. Atomic API key cap trigger: serialize concurrent inserts per user and enforce Hobby max 2 active keys
create or replace function public.guard_api_key_insert()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
  v_tier text;
  v_active_count int;
begin
  if new.revoked_at is null then
    perform pg_advisory_xact_lock(hashtext('api_keys:' || new.user_id::text));

    select lower(coalesce(tier, 'hobby'))
      into v_tier
      from public.profiles
      where id = new.user_id;

    if coalesce(v_tier, 'hobby') = 'hobby' then
      select count(*)
        into v_active_count
        from public.api_keys
        where user_id = new.user_id
          and revoked_at is null;
      if v_active_count >= 2 then
        raise exception 'Hobby tier supports at most 2 active API keys. Revoke an unused key before creating another.'
          using errcode = '22023';
      end if;
    end if;
  end if;

  return new;
end;
$$;

revoke all on function public.guard_api_key_insert() from public, anon, authenticated;

drop trigger if exists protect_api_key_insert on public.api_keys;
create trigger protect_api_key_insert
  before insert on public.api_keys
  for each row execute function public.guard_api_key_insert();

-- 7. Strict Row-Level Security (RLS)
alter table public.profiles enable row level security;
alter table public.api_keys enable row level security;
alter table public.upgrade_requests enable row level security;

drop policy if exists "Users can view own profile" on public.profiles;
create policy "Users can view own profile"
  on public.profiles
  for select
  using (auth.uid() = id);

drop policy if exists "Admin owner can view all profiles" on public.profiles;
create policy "Admin owner can view all profiles"
  on public.profiles
  for select
  using (public.is_sutra_owner());

drop policy if exists "Users can insert own profile" on public.profiles;
create policy "Users can insert own profile"
  on public.profiles
  for insert
  with check (auth.uid() = id);

drop policy if exists "Users can update own profile metadata" on public.profiles;
create policy "Users can update own profile metadata"
  on public.profiles
  for update
  using (auth.uid() = id)
  with check (auth.uid() = id);

drop policy if exists "Users can view own api keys" on public.api_keys;
create policy "Users can view own api keys"
  on public.api_keys
  for select
  using (auth.uid() = user_id);

drop policy if exists "Admin owner can view all api keys" on public.api_keys;
create policy "Admin owner can view all api keys"
  on public.api_keys
  for select
  using (public.is_sutra_owner());

drop policy if exists "Users can insert own api keys" on public.api_keys;
drop policy if exists "Users can update own api keys" on public.api_keys;
drop policy if exists "Users can delete own api keys" on public.api_keys;
drop policy if exists "Admin owner can update api keys" on public.api_keys;

-- All tenant API key mutations must go through server-side Next.js routes (service_role)
revoke insert, update, delete, truncate, references, trigger on table public.api_keys from anon, authenticated;

drop policy if exists "Users can view own upgrade requests" on public.upgrade_requests;
create policy "Users can view own upgrade requests"
  on public.upgrade_requests
  for select
  using (auth.uid() = user_id);

drop policy if exists "Users can submit own upgrade requests" on public.upgrade_requests;
create policy "Users can submit own upgrade requests"
  on public.upgrade_requests
  for insert
  with check (auth.uid() = user_id);

drop policy if exists "Admin owner can view all upgrade requests" on public.upgrade_requests;
create policy "Admin owner can view all upgrade requests"
  on public.upgrade_requests
  for select
  using (public.is_sutra_owner());

-- 8. Backfill any pre-existing auth.users rows missing a public.profiles row
insert into public.profiles (
  id,
  github_username,
  avatar_url,
  first_name,
  last_name,
  workspace_name,
  tenant_namespace,
  tier,
  max_docs,
  max_collections,
  max_qps,
  theme_preference,
  onboarding_completed
)
select
  u.id,
  coalesce(
    nullif(trim(u.raw_user_meta_data ->> 'user_name'), ''),
    nullif(trim(u.raw_user_meta_data ->> 'preferred_username'), ''),
    nullif(trim(u.raw_user_meta_data ->> 'name'), ''),
    nullif(split_part(coalesce(u.email, ''), '@', 1), '')
  ),
  coalesce(
    nullif(trim(u.raw_user_meta_data ->> 'avatar_url'), ''),
    nullif(trim(u.raw_user_meta_data ->> 'picture'), '')
  ),
  nullif(split_part(trim(coalesce(nullif(trim(u.raw_user_meta_data ->> 'full_name'), ''), nullif(trim(u.raw_user_meta_data ->> 'name'), ''), '')), ' ', 1), ''),
  null,
  coalesce(
    coalesce(
      nullif(trim(u.raw_user_meta_data ->> 'user_name'), ''),
      nullif(trim(u.raw_user_meta_data ->> 'preferred_username'), ''),
      nullif(trim(u.raw_user_meta_data ->> 'name'), ''),
      nullif(split_part(coalesce(u.email, ''), '@', 1), '')
    ) || '''s Workspace',
    'Personal Workspace'
  ),
  public.generate_workspace_slug(
    coalesce(
      nullif(trim(u.raw_user_meta_data ->> 'user_name'), ''),
      nullif(trim(u.raw_user_meta_data ->> 'preferred_username'), ''),
      nullif(trim(u.raw_user_meta_data ->> 'name'), ''),
      nullif(split_part(coalesce(u.email, ''), '@', 1), ''),
      'workspace'
    ),
    u.id
  ),
  'hobby',
  50000,
  3,
  10,
  'dark',
  false
from auth.users u
where not exists (
  select 1 from public.profiles p where p.id = u.id
)
on conflict (id) do nothing;
