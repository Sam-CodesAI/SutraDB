-- SutraDB Cloud Control Plane Schema (Supabase / PostgreSQL)
-- Run in the Supabase SQL Editor after enabling GitHub OAuth under Authentication -> Providers.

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
  created_at timestamptz not null default now()
);

-- 2. API key metadata only (raw secrets are returned once by sutradb-server and never stored)
create table if not exists public.api_keys (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles(id) on delete cascade,
  sutra_key_id text not null unique,
  key_prefix text not null,
  name text not null,
  revoked_at timestamptz,
  created_at timestamptz not null default now()
);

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

-- 4. Auto-provision tenant profile on OAuth sign-up
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
  v_username text;
  v_avatar text;
  v_namespace text;
begin
  v_username := coalesce(
    new.raw_user_meta_data ->> 'user_name',
    new.raw_user_meta_data ->> 'preferred_username',
    new.raw_user_meta_data ->> 'name',
    split_part(coalesce(new.email, ''), '@', 1)
  );
  v_avatar := new.raw_user_meta_data ->> 'avatar_url';
  v_namespace := 't_' || substr(replace(new.id::text, '-', ''), 1, 10);

  insert into public.profiles (
    id,
    github_username,
    avatar_url,
    tenant_namespace,
    tier,
    max_docs,
    max_collections,
    max_qps
  )
  values (
    new.id,
    nullif(v_username, ''),
    nullif(v_avatar, ''),
    v_namespace,
    'hobby',
    50000,
    3,
    10
  )
  on conflict (id) do nothing;

  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user();

-- 5. Strict Row-Level Security (RLS)
alter table public.profiles enable row level security;
alter table public.api_keys enable row level security;
alter table public.upgrade_requests enable row level security;

drop policy if exists "Users can view own profile" on public.profiles;
create policy "Users can view own profile"
  on public.profiles
  for select
  using (auth.uid() = id);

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

drop policy if exists "Users can insert own api keys" on public.api_keys;
create policy "Users can insert own api keys"
  on public.api_keys
  for insert
  with check (auth.uid() = user_id);

drop policy if exists "Users can update own api keys" on public.api_keys;
create policy "Users can update own api keys"
  on public.api_keys
  for update
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

drop policy if exists "Users can delete own api keys" on public.api_keys;
create policy "Users can delete own api keys"
  on public.api_keys
  for delete
  using (auth.uid() = user_id);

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
  using (
    exists (
      select 1
      from public.profiles p
      where p.id = auth.uid()
        and p.github_username = 'Sam-CodesAI'
    )
  );
